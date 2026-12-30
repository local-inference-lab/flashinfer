"""CPU contract tests for resolve_l2_cache_bytes migration and PreparationSession forwarding."""

from __future__ import annotations

from dataclasses import replace

import pytest

from b12x._lib.utils.l2 import (
    DEFAULT_L2_CACHE_BYTES,
    DEFAULT_SM121_L2_CACHE_BYTES,
    device_l2_cache_bytes_scope,
    resolve_l2_cache_bytes,
)
from b12x.attention.dense_mla import _tuning as dense_mla_tuning
from b12x.gemm._bmm import _tuning as bmm_tuning
from b12x.preparation import (
    DetectedDevice,
    DeviceIdentity,
    FrozenMapping,
    Knob,
    MemoryRequirements,
    ParameterBinding,
    Plan,
    PreparationSession,
    PreparedCall,
    TuningContract,
)
from b12x.sequence.kda_prefill import _segment as kda_segment
from b12x.sequence.kda_prefill import _tuning as kda_tuning

_MIB = 1 << 20
_SM121_48 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
_SM120_170 = DeviceIdentity("nvidia", (12, 0), 170, "NVIDIA GeForce RTX 5090")


def test_device_l2_scope_and_preparation_session_l2_forwarding() -> None:
    """PreparationSession keeps DeviceIdentity for contracts while propagating
    DetectedDevice.l2_cache_size via device_l2_cache_bytes_scope without leaking
    across unrelated identities or device=None.
    """
    dev_48m = DetectedDevice(None, _SM121_48, l2_cache_size=48 * _MIB)
    dev_24m = DetectedDevice(None, _SM121_48, l2_cache_size=24 * _MIB)
    cpu_only = DetectedDevice(None, None)

    # Scope matches exact identity, never leaks to other identities, None, or
    # nested unscoped sessions, and never overrides explicit DetectedDevice.l2_cache_size.
    with device_l2_cache_bytes_scope(_SM121_48, 48 * _MIB):
        assert resolve_l2_cache_bytes(_SM121_48) == 48 * _MIB
        assert resolve_l2_cache_bytes(_SM120_170) == DEFAULT_L2_CACHE_BYTES
        assert resolve_l2_cache_bytes(None) == DEFAULT_L2_CACHE_BYTES
        assert resolve_l2_cache_bytes(dev_24m) == 24 * _MIB
        with device_l2_cache_bytes_scope(_SM121_48, None):
            assert resolve_l2_cache_bytes(_SM121_48) == DEFAULT_SM121_L2_CACHE_BYTES
        assert resolve_l2_cache_bytes(_SM121_48) == 48 * _MIB
    assert resolve_l2_cache_bytes(_SM121_48) == DEFAULT_SM121_L2_CACHE_BYTES

    seen_devices: list[object] = []

    def _default_cfg(_query, device):
        seen_devices.append(device)
        l2 = 0 if device is None else resolve_l2_cache_bytes(device)
        return FrozenMapping({"mode": "wide" if l2 >= 36 * _MIB else "narrow"})

    contract = TuningContract(
        component_id="test.l2_forward",
        query_schema_version=1,
        config_schema_version=1,
        query_fields=frozenset({"tag"}),
        config_fields=frozenset({"mode"}),
        encode_query=lambda q: {"tag": q},
        encode_config=lambda c: dict(c),
        decode_config=lambda p: FrozenMapping(p),
        validate_query=lambda _q, _d: None,
        validate_config=lambda _q, _c, _d: None,
        default_config=_default_cfg,
        knobs=(
            Knob(
                name="mode",
                values=("narrow", "wide"),
                binding=ParameterBinding.RUNTIME,
            ),
        ),
    )

    def _make_plan():
        return Plan(
            contract=contract,
            query="q0",
            invocation=FrozenMapping(),
            _compile_jobs=lambda _c, _d: (),
            _memory_requirements=lambda _c, _d: MemoryRequirements(),
            _materialize=lambda sel, _d: sel.config,
        )

    plan_wide = _make_plan()
    with PreparationSession(
        device=dev_48m, autotune=False, compile_workers=0
    ) as session:
        result_wide = session.prepare(
            (
                plan_wide.request(
                    name="wide",
                    prepare_call=lambda _st: PreparedCall(run=lambda: None),
                ),
            )
        )
    assert result_wide.selections["wide"].config["mode"] == "wide"
    assert seen_devices and all(d == _SM121_48 for d in seen_devices)

    seen_devices.clear()
    plan_narrow = _make_plan()
    with PreparationSession(
        device=dev_24m, autotune=False, compile_workers=0
    ) as session:
        result_narrow = session.prepare(
            (
                plan_narrow.request(
                    name="narrow",
                    prepare_call=lambda _st: PreparedCall(run=lambda: None),
                ),
            )
        )
    assert result_narrow.selections["narrow"].config["mode"] == "narrow"

    seen_devices.clear()
    plan_cpu = _make_plan()
    with PreparationSession(
        device=cpu_only, autotune=False, compile_workers=0
    ) as session:
        result_cpu = session.prepare(
            (
                plan_cpu.request(
                    name="cpu",
                    prepare_call=lambda _st: PreparedCall(run=lambda: None),
                ),
            )
        )
    assert result_cpu.selections["cpu"].config["mode"] == "narrow"
    assert seen_devices and all(d is None for d in seen_devices)


def _dense_mla_query(
    *,
    mode: str = "extend",
    query_rows: int = 64,
    max_batch: int = 2,
    cache_tokens: int = 10240,
    num_q_heads: int = 16,
    kv_dtype: str = "bfloat16",
    autotune_effort: str = "default",
) -> dense_mla_tuning.DenseMlaQuery:
    page_size = 64
    width = (cache_tokens + page_size - 1) // page_size
    num_pages = max_batch * width
    return dense_mla_tuning.DenseMlaQuery(
        mode=mode,
        q_dtype="bfloat16",
        kv_dtype=kv_dtype,
        num_q_heads=num_q_heads,
        qk_head_dim=576,
        v_head_dim=512,
        page_size=page_size,
        query_rows=query_rows,
        max_batch=max_batch,
        cache_tokens=cache_tokens,
        physical_record_width=576,
        window_size=None,
        causal=True,
        use_cuda_graph=False,
        max_page_table_width=width,
        num_cache_pages=num_pages,
        abi=FrozenMapping(),
        partial_dtype="float32",
        max_splits=None,
        max_partial_rows=None,
        autotune_effort=autotune_effort,
    )


def test_dense_mla_sm121_l2_thresholds_resolve_from_device_l2() -> None:
    """dense_mla scales SM121 L2 overflow/split thresholds from resolve_l2_cache_bytes
    while preserving exact 24 MiB GB10, 96 MiB SM120, and device=None defaults.
    """
    # query_rows=64, max_batch=2, heads=16 -> independent_tiles=128 (choose_num_splits=1).
    # Active KV = 2 * 10240 * 576 * 2 = 22.5 MiB:
    # - 48 MiB L2 (overflow=32 MiB) -> 1 split
    # - 24 MiB L2 (overflow=16 MiB, extend_split=9 MiB) -> ceil(22.5/9) = 3 splits
    # - 12 MiB L2 (overflow=8 MiB, extend_split=4.5 MiB) -> ceil(22.5/4.5) = 5 splits
    q_ext = _dense_mla_query(
        mode="extend", query_rows=64, max_batch=2, cache_tokens=10240
    )
    dev_24m = DetectedDevice(
        None, _SM121_48, l2_cache_size=DEFAULT_SM121_L2_CACHE_BYTES
    )
    dev_48m = DetectedDevice(None, _SM121_48, l2_cache_size=48 * _MIB)
    dev_12m = DetectedDevice(None, _SM121_48, l2_cache_size=12 * _MIB)
    dev_sm120 = DetectedDevice(None, _SM120_170, l2_cache_size=96 * _MIB)

    cfg_ident = dense_mla_tuning.TUNING.default_config(q_ext, _SM121_48)
    cfg_24m = dense_mla_tuning.TUNING.default_config(q_ext, dev_24m)
    cfg_48m = dense_mla_tuning.TUNING.default_config(q_ext, dev_48m)
    cfg_12m = dense_mla_tuning.TUNING.default_config(q_ext, dev_12m)
    assert cfg_ident == cfg_24m
    assert (cfg_48m.max_splits, cfg_24m.max_splits, cfg_12m.max_splits) == (1, 3, 5)

    # End-to-end PreparationSession forwards DetectedDevice.l2_cache_size to dense_mla.
    for dev, expected_splits in ((dev_48m, 1), (dev_24m, 3), (dev_12m, 5)):
        plan = Plan(
            contract=dense_mla_tuning.TUNING,
            query=q_ext,
            invocation=FrozenMapping(),
            _compile_jobs=lambda _c, _d: (),
            _memory_requirements=lambda _c, _d: MemoryRequirements(),
            _materialize=lambda sel, _d: sel.config,
        )
        with PreparationSession(
            device=dev, autotune=False, compile_workers=0
        ) as session:
            result = session.prepare(
                (
                    plan.request(
                        name="dmla",
                        prepare_call=lambda _st: PreparedCall(run=lambda: None),
                    ),
                )
            )
        assert result.selections["dmla"].config.max_splits == expected_splits

    # SM120 and device=None remain unaffected by SM121 L2 scaling.
    assert (
        dense_mla_tuning._sm121_l2_min_splits(
            q_ext, max_attended_tokens=10240, device=None
        )
        == 1
    )
    assert (
        dense_mla_tuning._sm121_l2_min_splits(
            q_ext, max_attended_tokens=10240, device=_SM120_170
        )
        == 1
    )
    assert (
        dense_mla_tuning._sm121_l2_min_splits(
            q_ext, max_attended_tokens=10240, device=dev_sm120
        )
        == 1
    )
    assert dense_mla_tuning.TUNING.default_config(
        q_ext, _SM120_170
    ) == dense_mla_tuning.TUNING.default_config(q_ext, dev_sm120)

    # Fuzz default_config in choices across efforts and device representations.
    q_ver = _dense_mla_query(
        mode="verify",
        query_rows=12,
        max_batch=4,
        cache_tokens=8192,
        kv_dtype="float8_e4m3fn",
    )
    for base_q in (q_ext, q_ver):
        for effort in ("off", "default", "audit"):
            q = replace(base_q, autotune_effort=effort)
            for dev in (
                None,
                DetectedDevice(None, None),
                _SM120_170,
                dev_sm120,
                _SM121_48,
                dev_12m,
                dev_24m,
                dev_48m,
            ):
                default_cfg = dense_mla_tuning.TUNING.default_config(q, dev)
                dense_mla_tuning.TUNING.validate_config(q, default_cfg, dev)
                choices = [cfg for _, cfg in dense_mla_tuning.TUNING.choices(q, dev)]
                assert default_cfg in choices
            assert dense_mla_tuning.TUNING.default_config(
                q, DetectedDevice(None, None)
            ) == dense_mla_tuning.TUNING.default_config(q, None)


def test_bmm_sm121_l2_cap_resolves_from_device_l2(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """gemm._bmm scales SM121 128-row-tile L2 cap from resolve_l2_cache_bytes while
    preserving exact 24 MiB GB10, 96 MiB SM120, and device=None defaults.
    """
    monkeypatch.setattr(bmm_tuning, "_supports_ptx92_e4m3_to_bf16", lambda: True)

    # Qualified geometry: b_major='n', K=256, N=512, M=256, G=64 -> base='prefill_128x128'.
    # Working set = 64 * (256 * 768 + 256 * 512) = 20.0 MiB:
    # - 24 MiB SM121 (cap=16 MiB) -> prefill_64x128
    # - 36 MiB SM121 (cap=24 MiB) -> prefill_128x128
    q_20m = bmm_tuning.BmmQuery(
        batch=64,
        max_rows=256,
        in_features=256,
        out_features=512,
        b_major="n",
        sf_axis="n",
    )
    ws_20m = bmm_tuning._row_tile_128_working_set_bytes(
        groups=64, in_features=256, out_features=512
    )
    assert ws_20m == 20 * _MIB

    dev_24m = DetectedDevice(None, _SM121_48, l2_cache_size=24 * _MIB)
    dev_36m = DetectedDevice(None, _SM121_48, l2_cache_size=36 * _MIB)
    dev_12m = DetectedDevice(None, _SM121_48, l2_cache_size=12 * _MIB)
    dev_sm120 = DetectedDevice(None, _SM120_170, l2_cache_size=96 * _MIB)

    cfg_ident = bmm_tuning.TUNING.default_config(q_20m, _SM121_48)
    cfg_24m = bmm_tuning.TUNING.default_config(q_20m, dev_24m)
    cfg_36m = bmm_tuning.TUNING.default_config(q_20m, dev_36m)
    assert cfg_ident == cfg_24m
    assert cfg_24m.schedule == "prefill_64x128"
    assert cfg_36m.schedule == "prefill_128x128"

    # End-to-end PreparationSession forwards DetectedDevice.l2_cache_size to gemm.bmm.
    for dev, expected_sched in (
        (dev_24m, "prefill_64x128"),
        (dev_36m, "prefill_128x128"),
    ):
        plan = Plan(
            contract=bmm_tuning.TUNING,
            query=q_20m,
            invocation=FrozenMapping(),
            _compile_jobs=lambda _c, _d: (),
            _memory_requirements=lambda _c, _d: MemoryRequirements(),
            _materialize=lambda sel, _d: sel.config,
        )
        with PreparationSession(
            device=dev, autotune=False, compile_workers=0
        ) as session:
            result = session.prepare(
                (
                    plan.request(
                        name="bmm",
                        prepare_call=lambda _st: PreparedCall(run=lambda: None),
                    ),
                )
            )
        assert result.selections["bmm"].config.schedule == expected_sched

    # Qualified G=32, K=256, N=512, M=256 -> working set = 10.0 MiB:
    # - 12 MiB SM121 (cap=8 MiB) -> prefill_64x128
    # - 24 MiB SM121 (cap=16 MiB) -> prefill_128x128
    q_10m = bmm_tuning.BmmQuery(
        batch=32,
        max_rows=256,
        in_features=256,
        out_features=512,
        b_major="n",
        sf_axis="n",
    )
    assert (
        bmm_tuning._row_tile_128_working_set_bytes(
            groups=32, in_features=256, out_features=512
        )
        == 10 * _MIB
    )
    assert bmm_tuning.TUNING.default_config(q_10m, dev_12m).schedule == "prefill_64x128"
    assert (
        bmm_tuning.TUNING.default_config(q_10m, dev_24m).schedule == "prefill_128x128"
    )

    # SM120 and device=None remain identical across DetectedDevice and DeviceIdentity.
    assert bmm_tuning.TUNING.default_config(
        q_20m, _SM120_170
    ) == bmm_tuning.TUNING.default_config(q_20m, dev_sm120)
    assert bmm_tuning.TUNING.default_config(
        q_20m, None
    ) == bmm_tuning.TUNING.default_config(q_20m, _SM120_170)

    for base_q in (q_20m, q_10m):
        for effort in ("off", "default", "audit"):
            q = replace(base_q, autotune_effort=effort)
            for dev in (
                None,
                DetectedDevice(None, None),
                _SM120_170,
                dev_sm120,
                _SM121_48,
                dev_12m,
                dev_24m,
                dev_36m,
            ):
                default_cfg = bmm_tuning.TUNING.default_config(q, dev)
                bmm_tuning.TUNING.validate_config(q, default_cfg, dev)
                choices = [cfg for _, cfg in bmm_tuning.TUNING.choices(q, dev)]
                assert default_cfg in choices
            assert bmm_tuning.TUNING.default_config(
                q, DetectedDevice(None, None)
            ) == bmm_tuning.TUNING.default_config(q, None)


def _kda_query(
    *,
    heads: int,
    max_seqs: int,
    max_tokens: int,
    null_state_index: int | None = 0,
    autotune_effort: str = "default",
) -> kda_tuning.KdaPrefillQuery:
    return kda_tuning.KdaPrefillQuery(
        heads=heads,
        head_dim=128,
        model_dtype="bfloat16",
        state_dtype="float32",
        qk_l2norm=True,
        checkpoint_export=False,
        max_tokens=max_tokens,
        max_seqs=max_seqs,
        max_state_slots=2 + 4 * max_seqs,
        null_state_index=null_state_index,
        autotune_effort=autotune_effort,
    )


def test_kda_prefill_and_segment_sm121_l2_thresholds_resolve_from_device_l2() -> None:
    """kda_prefill and kda_prefill._segment resolve SM121 L2 state/window caps via
    resolve_l2_cache_bytes while preserving 24 MiB GB10, SM120, and device=None defaults.
    """
    dev_24m = DetectedDevice(None, _SM121_48, l2_cache_size=24 * _MIB)
    dev_48m = DetectedDevice(None, _SM121_48, l2_cache_size=48 * _MIB)
    dev_sm120 = DetectedDevice(None, _SM120_170, l2_cache_size=96 * _MIB)

    # 1. State-bytes threshold (L2 // 6):
    # max_seqs=3, heads=32 -> state_bytes = 3 * 32 * 64 KiB = 6 MiB:
    # - 24 MiB L2 (state_max=4 MiB) -> segment widens to full total; prefill uses 112 MiB budget.
    # - large L2 (state_max >= 8 MiB and >= base_window_bytes) -> segment keeps base_window;
    #   prefill uses SM121_WINDOW_BYTES_BUDGET (9 MiB).
    q_state6m = _kda_query(heads=32, max_seqs=3, max_tokens=16384)
    total = kda_tuning.tiles_capacity(q_state6m.max_tokens, q_state6m.max_seqs)
    base_w = kda_segment._base_segment_window(q_state6m)
    assert total > base_w
    base_w_bytes = base_w * q_state6m.heads * kda_tuning.WORKSPACE_RECORD_BYTES
    dev_large_l2 = DetectedDevice(
        None, _SM121_48, l2_cache_size=max(48 * _MIB, base_w_bytes + _MIB)
    )

    assert kda_segment.SEGMENT_TUNING.default_config(
        q_state6m, _SM121_48
    ) == kda_segment.SEGMENT_TUNING.default_config(q_state6m, dev_24m)
    assert kda_tuning.TUNING.default_config(
        q_state6m, _SM121_48
    ) == kda_tuning.TUNING.default_config(q_state6m, dev_24m)

    assert (
        kda_segment.SEGMENT_TUNING.default_config(q_state6m, dev_24m).window_tiles
        == total
    )
    assert (
        kda_segment.SEGMENT_TUNING.default_config(q_state6m, dev_large_l2).window_tiles
        == base_w
    )
    assert (
        kda_tuning._window_bytes_budget(q_state6m, dev_24m)
        == kda_tuning._SM121_LARGE_WINDOW_BYTES_BUDGET
    )
    assert (
        kda_tuning._window_bytes_budget(q_state6m, dev_48m)
        == kda_tuning.SM121_WINDOW_BYTES_BUDGET
    )

    # End-to-end PreparationSession forwards DetectedDevice.l2_cache_size to kda segment.
    for dev, expected_window in ((dev_24m, total), (dev_large_l2, base_w)):
        plan = Plan(
            contract=kda_segment.SEGMENT_TUNING,
            query=q_state6m,
            invocation=FrozenMapping(),
            _compile_jobs=lambda _c, _d: (),
            _memory_requirements=lambda _c, _d: MemoryRequirements(),
            _materialize=lambda sel, _d: sel.config,
        )
        with PreparationSession(
            device=dev, autotune=False, compile_workers=0
        ) as session:
            result = session.prepare(
                (
                    plan.request(
                        name="kda_seg",
                        prepare_call=lambda _st: PreparedCall(run=lambda: None),
                    ),
                )
            )
        assert result.selections["kda_seg"].config.window_tiles == expected_window

    # 2. Segment base_window_bytes threshold (== l2_capacity_bytes):
    # max_seqs=1, heads=32 -> state_bytes = 2 MiB (fits in >= 12 MiB L2),
    # base_window_bytes = 32 * 32 * WORKSPACE_RECORD_BYTES.
    q_win = _kda_query(heads=32, max_seqs=1, max_tokens=16384)
    win_total = kda_tuning.tiles_capacity(q_win.max_tokens, q_win.max_seqs)
    win_base = kda_segment._base_segment_window(q_win)
    win_bytes = win_base * q_win.heads * kda_tuning.WORKSPACE_RECORD_BYTES
    assert win_bytes > 12 * _MIB
    dev_below_win = DetectedDevice(None, _SM121_48, l2_cache_size=win_bytes - 1)
    dev_above_win = DetectedDevice(None, _SM121_48, l2_cache_size=win_bytes)
    assert (
        kda_segment.SEGMENT_TUNING.default_config(q_win, dev_below_win).window_tiles
        == win_total
    )
    assert (
        kda_segment.SEGMENT_TUNING.default_config(q_win, dev_above_win).window_tiles
        == win_base
    )

    # 3. SM120 and device=None remain unchanged across DetectedDevice and DeviceIdentity.
    for contract in (kda_tuning.TUNING, kda_segment.SEGMENT_TUNING):
        assert contract.default_config(
            q_state6m, _SM120_170
        ) == contract.default_config(q_state6m, dev_sm120)
        assert contract.default_config(q_state6m, None).v_split == 64

        for base_q in (q_state6m, q_win):
            for effort in ("off", "default", "audit"):
                q = replace(base_q, autotune_effort=effort)
                for dev in (
                    None,
                    DetectedDevice(None, None),
                    _SM120_170,
                    dev_sm120,
                    _SM121_48,
                    dev_24m,
                    dev_48m,
                    dev_large_l2,
                ):
                    default_cfg = contract.default_config(q, dev)
                    contract.validate_config(q, default_cfg, dev)
                    choices = [cfg for _, cfg in contract.choices(q, dev)]
                    assert default_cfg in choices
                assert contract.default_config(
                    q, DetectedDevice(None, None)
                ) == contract.default_config(q, None)


def test_plan_memory_requirements_uses_detected_device_l2_scope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unprepared Plan.memory_requirements() must resolve the same L2-aware default
    config as PreparationSession(autotune=False) on non-24 MiB SM121 devices.
    """
    from b12x.preparation import device as device_mod

    q_mla = _dense_mla_query(
        mode="extend", query_rows=64, max_batch=2, cache_tokens=10240
    )
    q_kda = _kda_query(heads=16, max_seqs=3, max_tokens=16384)
    # state_bytes = 3 * 16 * 64 KiB = 3 MiB:
    # - 12 MiB SM121 (state_max=2 MiB) -> 112 MiB window budget
    # - 24 MiB SM121 (state_max=4 MiB) -> 9 MiB window budget
    dev_12m = DetectedDevice(None, _SM121_48, l2_cache_size=12 * _MIB)
    dev_24m = DetectedDevice(None, _SM121_48, l2_cache_size=24 * _MIB)
    dev_48m = DetectedDevice(None, _SM121_48, l2_cache_size=48 * _MIB)

    for dev, expected_splits in ((dev_12m, 5), (dev_24m, 3), (dev_48m, 1)):
        monkeypatch.setattr(device_mod, "detect_device", lambda _d, d=dev: d)
        seen_configs: list[object] = []

        def _mem(config, _d, seen=seen_configs):
            seen.append(config)
            return MemoryRequirements()

        plan = Plan(
            contract=dense_mla_tuning.TUNING,
            query=q_mla,
            invocation=FrozenMapping(),
            _compile_jobs=lambda _c, _d: (),
            _memory_requirements=_mem,
            _materialize=lambda sel, _d: sel.config,
        )
        plan.memory_requirements()
        with PreparationSession(
            device=dev, autotune=False, compile_workers=0
        ) as session:
            result = session.prepare(
                (
                    plan.request(
                        name="mla",
                        prepare_call=lambda _st: PreparedCall(run=lambda: None),
                    ),
                )
            )
        assert seen_configs
        assert all(cfg == result.selections["mla"].config for cfg in seen_configs)
        assert seen_configs[0].max_splits == expected_splits

    for dev, expected_budget in (
        (dev_12m, kda_tuning._SM121_LARGE_WINDOW_BYTES_BUDGET),
        (dev_24m, kda_tuning.SM121_WINDOW_BYTES_BUDGET),
    ):
        monkeypatch.setattr(device_mod, "detect_device", lambda _d, d=dev: d)
        seen_configs = []

        def _mem_kda(config, _d, seen=seen_configs):
            seen.append(config)
            return MemoryRequirements()

        plan = Plan(
            contract=kda_tuning.TUNING,
            query=q_kda,
            invocation=FrozenMapping(),
            _compile_jobs=lambda _c, _d: (),
            _memory_requirements=_mem_kda,
            _materialize=lambda sel, _d: sel.config,
        )
        plan.memory_requirements()
        with PreparationSession(
            device=dev, autotune=False, compile_workers=0
        ) as session:
            result = session.prepare(
                (
                    plan.request(
                        name="kda",
                        prepare_call=lambda _st: PreparedCall(run=lambda: None),
                    ),
                )
            )
        assert seen_configs
        assert all(cfg == result.selections["kda"].config for cfg in seen_configs)
        assert kda_tuning._window_bytes_budget(q_kda, dev) == expected_budget
        assert seen_configs[0] == kda_tuning.TUNING.default_config(q_kda, dev)
