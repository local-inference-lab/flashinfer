"""Unit tests for CollectiveBucket varying_knobs calibration and PCIe bucketing."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from types import SimpleNamespace

import pytest

from b12x.preparation import (
    CollectiveBucket,
    CollectiveGrid,
    CollectiveRequirement,
    FrozenMapping,
    Knob,
    MemoryRequirements,
    ParameterBinding,
    ParameterSpace,
    Plan,
    PreparedCall,
    TuningContract,
)
from b12x.preparation import _collective
from b12x.preparation._efficiency import capture_autotune_effort
from b12x.preparation.session import _Obligation

from .test_collective_buckets import coordinate
from .test_defaults import Query
from .test_session import _deterministic_timer, session


@pytest.fixture
def host_races(monkeypatch):
    _deterministic_timer(monkeypatch)
    monkeypatch.setattr(_collective, "capture_benchmark_call", lambda call, **kw: call)


@dataclass(frozen=True)
class _LaunchConfig:
    width: int
    blocks: int


def _grid_for(size_bytes: int) -> CollectiveGrid:
    if size_bytes <= 16:
        return CollectiveGrid(upper_bytes=16, band=0)
    if size_bytes <= 32:
        return CollectiveGrid(upper_bytes=32, band=0)
    if size_bytes <= 64:
        return CollectiveGrid(upper_bytes=64, band=1)
    return CollectiveGrid(upper_bytes=256, band=1)


def _varying_declarations(
    sizes,
    *,
    blocks_by_size,
    latencies_by_size,
    widths=(1, 2, 4),
    limit=2,
    varying_knobs=("blocks",),
):
    knobs = (
        Knob(name="width", values=None, binding=ParameterBinding.COMPILE),
        Knob(name="blocks", values=None, binding=ParameterBinding.RUNTIME),
    )

    def parameters(query, device):
        return ParameterSpace.create(
            knobs,
            values={"width": widths, "blocks": blocks_by_size[query.rows]},
            autotune_effort=capture_autotune_effort(),
        )

    tuning = TuningContract(
        component_id="test.varying_bucket",
        query_schema_version=1,
        config_schema_version=1,
        query_fields=frozenset({"rows"}),
        config_fields=frozenset({"width", "blocks"}),
        encode_query=lambda q: {"rows": q.rows},
        encode_config=asdict,
        decode_config=lambda d: _LaunchConfig(**d),
        validate_query=lambda q, d: None,
        validate_config=lambda q, c, d: None,
        default_config=lambda q, d: _LaunchConfig(widths[0], blocks_by_size[q.rows][0]),
        knobs=knobs,
        parameters=parameters,
        materialize=lambda q, d, a: _LaunchConfig(**a),
        collective_signature=lambda q: {"rows": q.rows},
        collective_bucket=lambda q: CollectiveBucket(
            identity={"family": "varying"},
            size_bytes=q.rows,
            limit=limit,
            grid=_grid_for(q.rows),
            varying_knobs=varying_knobs,
        ),
    )

    items = []
    for size in sizes:
        plan = Plan(
            contract=tuning,
            query=Query(size),
            _compile_jobs=lambda c, d: (),
            _memory_requirements=lambda c, d: MemoryRequirements(),
            _materialize=lambda s, d, sz=size: SimpleNamespace(
                rows=sz,
                config=s.config,
                latency=latencies_by_size[sz][(s.config.width, s.config.blocks)],
            ),
            _benchmark_call=lambda s: PreparedCall(
                run=lambda: 6.0 + s.latency,
                output=6.0 + s.latency,
                produce=lambda: None,
            ),
        )
        items.append(
            plan.request(
                name=f"rows-{size}",
                collective=CollectiveRequirement(key=f"rows-{size}", ranks=(0, 1)),
                prepare_call=lambda s: PreparedCall(
                    run=lambda: s.latency, output=s.latency
                ),
            )
        )
    return tuple(items)


@pytest.mark.parametrize(
    "varying_knobs,match",
    [
        (("1bad",), "identifier"),
        (("",), "identifier"),
        ((123,), "identifier"),
        (("blocks", "blocks"), "unique"),
    ],
)
def test_collective_bucket_rejects_invalid_varying_knobs_syntax(varying_knobs, match):
    with pytest.raises(ValueError, match=match):
        CollectiveBucket(
            identity={"family": "bad"},
            size_bytes=16,
            limit=2,
            grid=CollectiveGrid(upper_bytes=16, band=0),
            varying_knobs=varying_knobs,
        )


def test_tuning_bucket_enforces_varying_knob_contract_invariants():
    knobs_when = (
        Knob(name="width", values=(1, 2), binding=ParameterBinding.COMPILE),
        Knob(name="mode", values=(0, 1), binding=ParameterBinding.RUNTIME),
        Knob(
            name="sub",
            values=(1, 2),
            binding=ParameterBinding.RUNTIME,
            when={"mode": (1,)},
        ),
    )

    def _make_obligation(knobs, varying_knobs):
        contract = TuningContract(
            component_id="test.validate_varying",
            query_schema_version=1,
            config_schema_version=1,
            query_fields=frozenset({"rows"}),
            config_fields=frozenset({k.name for k in knobs}),
            encode_query=lambda q: {"rows": q.rows},
            encode_config=lambda c: dict(c),
            decode_config=lambda d: FrozenMapping(d),
            validate_query=lambda q, d: None,
            validate_config=lambda q, c, d: None,
            default_config=lambda q, d: FrozenMapping(
                {k.name: k.values[0] for k in knobs}
            ),
            knobs=knobs,
            parameters=lambda q, d: ParameterSpace(
                knobs=knobs, autotune_effort=capture_autotune_effort()
            ),
            materialize=lambda q, d, a: FrozenMapping(a),
            collective_signature=lambda q: {"rows": q.rows},
            collective_bucket=lambda q: CollectiveBucket(
                identity={"family": "check"},
                size_bytes=16,
                limit=2,
                grid=CollectiveGrid(upper_bytes=16, band=0),
                varying_knobs=varying_knobs,
            ),
        )
        cfg = contract.configure(Query(16), device=None, search=True)
        plan = Plan(
            contract=contract,
            query=Query(16),
            _compile_jobs=lambda c, d: (),
            _memory_requirements=lambda c, d: MemoryRequirements(),
            _materialize=lambda s, d: SimpleNamespace(),
        )
        req = plan.request(
            name="check",
            collective=CollectiveRequirement(key="check", ranks=(0, 1)),
            prepare_call=lambda s: PreparedCall(run=lambda: None),
        )
        ob = _Obligation(req, cfg)
        ob.candidates = list(contract.iterate(cfg))
        return ob

    # Unknown knob name
    with pytest.raises(ValueError, match="not in contract"):
        _collective.tuning_bucket(_make_obligation(knobs_when, ("missing",)))
    # COMPILE-bound knob rejected
    with pytest.raises(ValueError, match="must be runtime-bound"):
        _collective.tuning_bucket(_make_obligation(knobs_when, ("width",)))
    # Conditional `when` dependency rejected
    with pytest.raises(ValueError, match="conditional dependency"):
        _collective.tuning_bucket(_make_obligation(knobs_when, ("mode",)))
    # All knobs varying rejected (leaves 0 non-varying knobs)
    all_rt = (
        Knob(name="a", values=(1, 2), binding=ParameterBinding.RUNTIME),
        Knob(name="b", values=(1, 2), binding=ParameterBinding.RUNTIME),
    )
    with pytest.raises(ValueError, match="at least one non-varying knob"):
        _collective.tuning_bucket(_make_obligation(all_rt, ("a", "b")))

    # Resolved space overriding RUNTIME -> COMPILE or adding a `when` dependency must also fail!
    ob_override = _make_obligation(
        (
            Knob(name="width", values=(1, 2), binding=ParameterBinding.COMPILE),
            Knob(name="blocks", values=(1, 2), binding=ParameterBinding.RUNTIME),
        ),
        ("blocks",),
    )
    ob_override.configuration = replace(
        ob_override.configuration,
        space=ParameterSpace(
            knobs=(
                Knob(name="width", values=(1, 2), binding=ParameterBinding.COMPILE),
                Knob(name="blocks", values=(1, 2), binding=ParameterBinding.COMPILE),
            ),
            autotune_effort=capture_autotune_effort(),
        ),
    )
    with pytest.raises(ValueError, match="must be runtime-bound"):
        _collective.tuning_bucket(ob_override)

    ob_space_when = _make_obligation(
        (
            Knob(name="width", values=(1, 2), binding=ParameterBinding.COMPILE),
            Knob(name="blocks", values=(1, 2), binding=ParameterBinding.RUNTIME),
            Knob(name="sub", values=(1, 2), binding=ParameterBinding.RUNTIME),
        ),
        ("blocks",),
    )
    ob_space_when.configuration = replace(
        ob_space_when.configuration,
        space=ParameterSpace(
            knobs=(
                Knob(name="width", values=(1, 2), binding=ParameterBinding.COMPILE),
                Knob(name="blocks", values=(1, 2), binding=ParameterBinding.RUNTIME),
                Knob(
                    name="sub",
                    values=(1, 2),
                    binding=ParameterBinding.RUNTIME,
                    when={"blocks": (1,)},
                ),
            ),
            autotune_effort=capture_autotune_effort(),
        ),
    )
    with pytest.raises(ValueError, match="conditional dependency"):
        _collective.tuning_bucket(ob_space_when)


def test_varying_knobs_refined_avoids_identical_blowup_and_admits_derived_and_absent(
    tmp_path, host_races
):
    # Sizes 16 (band 0 full anchor), 64 (refined), 256 (band 2 full anchor).
    # Identical catalogs across all three: blocks=(1, 2, 4), widths=(1, 2, 4) -> 9 candidates.
    # Limit=1 so each full anchor supplies 1 exact choice; refined must race only the 2 exact choices,
    # NOT expand across all 3 blocks of those widths!
    base_lat = {
        (1, 1): 10.0,
        (1, 2): 9.0,
        (1, 4): 8.0,
        (2, 1): 2.0,
        (2, 2): 3.0,
        (2, 4): 4.0,
        (4, 1): 6.0,
        (4, 2): 5.0,
        (4, 4): 7.0,
    }
    upper_lat = dict(base_lat)
    upper_lat[(4, 2)] = 1.5
    items = _varying_declarations(
        (16, 64, 256),
        blocks_by_size={16: (1, 2, 4), 64: (1, 2, 4), 256: (1, 2, 4)},
        latencies_by_size={16: base_lat, 64: base_lat, 256: upper_lat},
        limit=1,
    )
    with session(tmp_path) as engine:
        result = engine.prepare(items, coordinator=coordinate)
        cache_path = engine._cache.path
    # Refined (64) only measured the 2 exact parent winners: (2, 1) and (4, 2) -> zero blowup!
    assert result.coverage["rows-64"]["measured_count"] == 2
    assert result.coverage["rows-64"]["bucket_pruned_count"] == 7
    assert result.selections["rows-64"].config == _LaunchConfig(2, 1)

    # Corrupting refined's cached choice to an unchosen block (2, 2) with the same projection
    # must fail exact cache validation!
    payload = json.loads(cache_path.read_text())
    for key, rec in payload["records"].items():
        if rec["coverage"].get("bucket_pruned_count") == 7:
            rec["assignment"] = {"width": 2, "blocks": 2}
            rec["config"] = {"width": 2, "blocks": 2}
            rec["coverage"]["bucket_choices"] = [{"width": 2, "blocks": 2}]
    cache_path.write_text(json.dumps(payload))
    with session(tmp_path) as engine:
        with pytest.raises(ValueError, match="differ from its grid parents"):
            engine.prepare(
                _varying_declarations(
                    (16, 64, 256),
                    blocks_by_size={16: (1, 2, 4), 64: (1, 2, 4), 256: (1, 2, 4)},
                    latencies_by_size={16: base_lat, 64: base_lat, 256: upper_lat},
                    limit=1,
                ),
                coordinator=coordinate,
            )

    # Now middle shape (64) introduces a shape-specific derived block `7` (absent from parents)
    # that beats parent winner (2, 1), while upper parent wins a block `12` absent from middle.
    derived_lat = dict(base_lat)
    derived_lat[(1, 7)] = 15.0
    derived_lat[(2, 7)] = 1.0
    derived_lat[(4, 7)] = 1.8
    upper_absent_lat = dict(base_lat)
    upper_absent_lat[(1, 12)] = 11.0
    upper_absent_lat[(2, 12)] = 11.0
    upper_absent_lat[(4, 12)] = 1.2
    items_derived = _varying_declarations(
        (16, 64, 256),
        blocks_by_size={16: (1, 2, 4), 64: (1, 2, 4, 7), 256: (1, 2, 4, 12)},
        latencies_by_size={16: base_lat, 64: derived_lat, 256: upper_absent_lat},
        limit=1,
    )
    with session(tmp_path / "derived") as engine:
        res_d = engine.prepare(items_derived, coordinator=coordinate)
    # Middle must test: exact (2, 1) + derived (2, 7) + projected absent width=4 blocks (4, 1),(4, 2),(4, 4),(4, 7) = 6
    assert res_d.coverage["rows-64"]["measured_count"] == 6
    assert res_d.selections["rows-64"].config == _LaunchConfig(2, 7)
    # Cache reload succeeds cleanly.
    with session(tmp_path / "derived", cache_only=True) as engine:
        res_cached = engine.prepare(
            _varying_declarations(
                (16, 64, 256),
                blocks_by_size={16: (1, 2, 4), 64: (1, 2, 4, 7), 256: (1, 2, 4, 12)},
                latencies_by_size={
                    16: base_lat,
                    64: derived_lat,
                    256: upper_absent_lat,
                },
                limit=1,
            ),
            coordinator=coordinate,
        )
    assert res_cached.selections["rows-64"].config == _LaunchConfig(2, 7)


def test_varying_knobs_reused_exact_follower_derived_and_absent_representative(
    tmp_path, host_races
):
    # Fine interval upper_bytes=32: size 28 is representative (full), size 24 is reused follower.
    lat_28 = {
        (1, 1): 10.0,
        (1, 2): 9.0,
        (1, 7): 8.0,
        (2, 1): 2.0,
        (2, 2): 3.0,
        (2, 7): 4.0,
        (4, 1): 6.0,
        (4, 2): 5.0,
        (4, 7): 7.0,
    }

    # Case 1: Exact reuse when follower adds no new blocks in winning family (width=2).
    with session(tmp_path / "exact") as engine:
        res = engine.prepare(
            _varying_declarations(
                (24, 28),
                blocks_by_size={28: (1, 2, 7), 24: (1, 2, 7)},
                latencies_by_size={28: lat_28, 24: lat_28},
            ),
            coordinator=coordinate,
        )
    assert res.coverage["rows-24"]["measured_count"] == 0
    assert "bucket_reused_fallback" not in res.coverage["rows-24"]
    assert res.selections["rows-24"].config == _LaunchConfig(2, 1)

    # Case 2: Follower introduces derived block `6` (analogous to dcp_word derived blocks)
    # that beats representative's (2, 1). Must mini-race [(2, 1), (2, 6)] and win (2, 6).
    lat_24_derived = {
        (1, 1): 10.0,
        (1, 2): 9.0,
        (1, 6): 8.0,
        (2, 1): 2.0,
        (2, 2): 3.0,
        (2, 6): 1.5,
        (4, 1): 6.0,
        (4, 2): 5.0,
        (4, 6): 7.0,
    }
    with session(tmp_path / "follower_derived") as engine:
        res = engine.prepare(
            _varying_declarations(
                (24, 28),
                blocks_by_size={28: (1, 2, 7), 24: (1, 2, 6)},
                latencies_by_size={28: lat_28, 24: lat_24_derived},
            ),
            coordinator=coordinate,
        )
    assert res.coverage["rows-24"]["measured_count"] == 2
    assert res.coverage["rows-24"]["bucket_reused_fallback"] is True
    assert res.selections["rows-24"].config == _LaunchConfig(2, 6)
    with session(tmp_path / "follower_derived", cache_only=True) as engine:
        res_hit = engine.prepare(
            _varying_declarations(
                (24, 28),
                blocks_by_size={28: (1, 2, 7), 24: (1, 2, 6)},
                latencies_by_size={28: lat_28, 24: lat_24_derived},
            ),
            coordinator=coordinate,
        )
    assert res_hit.selections["rows-24"].config == _LaunchConfig(2, 6)

    # Case 3a: Representative wins its shape-specific block (2, 7) absent from follower;
    # follower has 1 matching block (6,) -> zero-measurement exact reuse.
    lat_28_win7 = dict(lat_28)
    lat_28_win7[(2, 7)] = 1.0
    lat_24_single = {(1, 6): 9.0, (2, 6): 2.0, (4, 6): 5.0}
    with session(tmp_path / "absent_single") as engine:
        res = engine.prepare(
            _varying_declarations(
                (24, 28),
                blocks_by_size={28: (1, 2, 7), 24: (6,)},
                latencies_by_size={28: lat_28_win7, 24: lat_24_single},
            ),
            coordinator=coordinate,
        )
    assert res.coverage["rows-24"]["measured_count"] == 0
    assert res.selections["rows-24"].config == _LaunchConfig(2, 6)

    # Case 3b: Representative wins (2, 7) absent from follower; follower has 3 matching blocks
    # (1, 2, 6) -> fallback mini-race over all 3 matching blocks.
    with session(tmp_path / "absent_multi") as engine:
        res = engine.prepare(
            _varying_declarations(
                (24, 28),
                blocks_by_size={28: (1, 2, 7), 24: (1, 2, 6)},
                latencies_by_size={28: lat_28_win7, 24: lat_24_derived},
            ),
            coordinator=coordinate,
        )
        cache_path = engine._cache.path
    assert res.coverage["rows-24"]["measured_count"] == 3
    assert res.coverage["rows-24"]["bucket_reused_fallback"] is True
    assert res.selections["rows-24"].config == _LaunchConfig(2, 6)

    # Case 3c: Corrupt cached choice outside winning family fails validation.
    payload = json.loads(cache_path.read_text())
    for rec in payload["records"].values():
        if rec["coverage"].get("bucket_reused_fallback"):
            rec["assignment"] = {"width": 4, "blocks": 1}
            rec["config"] = {"width": 4, "blocks": 1}
            rec["coverage"]["bucket_choices"] = [{"width": 4, "blocks": 1}]
    cache_path.write_text(json.dumps(payload))
    with session(tmp_path / "absent_multi") as engine:
        with pytest.raises(ValueError, match="differ from its grid parents"):
            engine.prepare(
                _varying_declarations(
                    (24, 28),
                    blocks_by_size={28: (1, 2, 7), 24: (1, 2, 6)},
                    latencies_by_size={28: lat_28_win7, 24: lat_24_derived},
                ),
                coordinator=coordinate,
            )


def _make_agh_query(
    *,
    tokens: int,
    local_heads: int = 8,
    head_dim: int = 128,
    world_size: int = 4,
    dtype: str = "torch.bfloat16",
    gather_transport: str = "barrier",
    gather_pull: bool = True,
    gather_twohop: bool = True,
    include_setup_head_dim: bool = True,
    exchange_offset: int = 0,
    exchange_counter_offset: int = 0,
    signal_words: int | None = 16,
    max_batch_size: int | None = 64,
    max_concurrent_channels: int = 1,
    out_shape=None,
    out_stride=None,
    inp_stride=None,
):
    from b12x.comm.pcie._collective_tuning import CollectiveConfig, CollectiveQuery

    shape = (tokens, local_heads, head_dim)
    if inp_stride is None:
        inp_stride = (local_heads * head_dim, head_dim, 1)
    if out_shape is None:
        out_shape = (tokens, world_size * local_heads, head_dim)
    if out_stride is None:
        out_stride = (world_size * local_heads * head_dim, head_dim, 1)
    setup = {
        "total_heads": world_size * local_heads,
        "query_head_dim": head_dim,
        "slot_bytes": 1 << 20,
        "exchange_chunks": 2,
        "exchange_offset": exchange_offset,
        "exchange_counter_offset": exchange_counter_offset,
        "threads_override": 0,
        "blocks_override": 0,
        "max_concurrent_channels": max_concurrent_channels,
    }
    if include_setup_head_dim:
        setup["head_dim"] = head_dim
    if signal_words is not None:
        setup["signal_words"] = signal_words
    if max_batch_size is not None:
        setup["max_batch_size"] = max_batch_size
    call = {
        "shape": shape,
        "stride": inp_stride,
        "dtype": dtype,
        "out_shape": out_shape,
        "out_stride": out_stride,
        "threads": 256,
        "block_limit": 16,
        "gather_transport": gather_transport,
        "disjoint_output": True,
        "word_aligned": True,
        "pack_aligned": True,
        "has_gate": False,
        "rank_major_out": False,
        "gather_pull": gather_pull,
        "gather_twohop": gather_twohop,
    }
    return CollectiveQuery(
        operation="all_gather_heads",
        world_size=world_size,
        rank=0,
        alternatives=FrozenMapping(
            {
                "dcp_word": FrozenMapping(
                    {
                        "surface": "PCIeDcp.all_gather_heads",
                        "topology": "staged",
                        "call": FrozenMapping(call),
                        "setup": FrozenMapping(setup),
                    }
                )
            }
        ),
        default=CollectiveConfig(implementation="dcp_word", threads=256, blocks=16),
    )


def test_all_gather_heads_bucket_thresholds_validation_and_isolation():
    from b12x.comm.pcie._collective_tuning import _bucket

    # Same regime on TP4 (tokens=8 and tokens=10 -> 16384 B and 20480 B)
    b8 = _bucket(
        _make_agh_query(tokens=8, world_size=4, gather_pull=False, gather_twohop=False)
    )
    b10 = _bucket(
        _make_agh_query(tokens=10, world_size=4, gather_pull=False, gather_twohop=False)
    )
    assert b8 is not None and b10 is not None
    assert b8.varying_knobs == ("blocks",)
    assert b8.identity == b10.identity

    # Realistic TP3 effective gather_pull threshold at 4096 B (including omitted gather_pull=None fallback):
    # barrier transport, local_heads=1, head_dim=128, bf16 (2 B): tokens=15 -> 3840 B (< 4096), tokens=16 -> 4096 B
    b_below_pull = _bucket(
        _make_agh_query(
            tokens=15,
            local_heads=1,
            head_dim=128,
            world_size=3,
            gather_transport="barrier",
            gather_pull=True,
            gather_twohop=False,
        )
    )
    b_above_pull = _bucket(
        _make_agh_query(
            tokens=16,
            local_heads=1,
            head_dim=128,
            world_size=3,
            gather_transport="barrier",
            gather_pull=True,
            gather_twohop=False,
        )
    )
    assert b_below_pull.identity != b_above_pull.identity
    b_below_pull_default = _bucket(
        _make_agh_query(
            tokens=15,
            local_heads=1,
            head_dim=128,
            world_size=3,
            gather_transport="barrier",
            gather_pull=None,
            gather_twohop=False,
        )
    )
    b_above_pull_default = _bucket(
        _make_agh_query(
            tokens=16,
            local_heads=1,
            head_dim=128,
            world_size=3,
            gather_transport="barrier",
            gather_pull=None,
            gather_twohop=False,
        )
    )
    assert b_below_pull_default.identity != b_above_pull_default.identity

    # Realistic TP8 effective gather_twohop threshold at 65536 B:
    # local_heads=8, head_dim=128, bf16: tokens=31 -> 63488 B (< 65536), tokens=32 -> 65536 B (>= 65536)
    b_below_twohop = _bucket(
        _make_agh_query(tokens=31, world_size=8, gather_pull=False, gather_twohop=True)
    )
    b_above_twohop = _bucket(
        _make_agh_query(tokens=32, world_size=8, gather_pull=False, gather_twohop=True)
    )
    assert b_below_twohop.identity != b_above_twohop.identity

    # Missing setup["head_dim"] does not crash; differing setup fields isolate buckets.
    b_no_hd = _bucket(
        _make_agh_query(
            tokens=8,
            gather_pull=False,
            gather_twohop=False,
            include_setup_head_dim=False,
        )
    )
    assert b_no_hd is not None
    assert b_no_hd.identity != b8.identity
    assert (
        _bucket(
            _make_agh_query(
                tokens=8, gather_pull=False, gather_twohop=False, exchange_offset=64
            )
        ).identity
        != b8.identity
    )
    assert (
        _bucket(
            _make_agh_query(
                tokens=8,
                gather_pull=False,
                gather_twohop=False,
                exchange_counter_offset=16,
            )
        ).identity
        != b8.identity
    )
    assert (
        _bucket(
            _make_agh_query(
                tokens=8, gather_pull=False, gather_twohop=False, signal_words=32
            )
        ).identity
        != b8.identity
    )
    assert (
        _bucket(
            _make_agh_query(
                tokens=8, gather_pull=False, gather_twohop=False, max_batch_size=128
            )
        ).identity
        != b8.identity
    )
    assert (
        _bucket(
            _make_agh_query(
                tokens=8,
                gather_pull=False,
                gather_twohop=False,
                max_concurrent_channels=2,
            )
        ).identity
        != b8.identity
    )

    # Non-contiguous input or mismatched out_shape volume bypasses bucketing.
    assert _bucket(_make_agh_query(tokens=8, inp_stride=(9999, 128, 1))) is None
    assert _bucket(_make_agh_query(tokens=8, out_shape=(8, 16, 128))) is None
    assert _bucket(_make_agh_query(tokens=8, out_stride=(99999, 128, 1))) is None


def test_plain_all_reduce_bucket_declares_varying_blocks_and_isolates_trimmed_wide_and_channels():
    from b12x.comm.pcie._collective_tuning import (
        CollectiveConfig,
        CollectiveQuery,
        _bucket,
    )

    def _make_ar(rows: int, *, has_live_rows=False, max_concurrent_channels=1):
        cols = 4096
        size_packs = (rows * cols) // 8
        call = {
            "dtype": "bfloat16",
            "shape": (rows, cols),
            "size_packs": size_packs,
            "threads": 256,
            "blocks": 16,
            "stage_input": True,
            "remote_push_region_packs": 1024,
            "payload_ready_region_packs": 1024,
            "has_live_rows": has_live_rows,
        }
        setup = {
            "shape": (rows, cols),
            "eager_buffer_bytes": 1 << 22,
            "eager_storage_shards": 4,
            "registered": False,
            "max_concurrent_channels": max_concurrent_channels,
        }
        return CollectiveQuery(
            operation="all_reduce",
            world_size=4,
            rank=0,
            alternatives=FrozenMapping(
                {
                    "remote_push_full": FrozenMapping(
                        {
                            "surface": "PCIeOneShot.all_reduce",
                            "topology": "staged",
                            "call": FrozenMapping(call),
                            "setup": FrozenMapping(setup),
                        }
                    )
                }
            ),
            default=CollectiveConfig(
                implementation="remote_push_full", threads=256, blocks=16
            ),
        )

    b_small = _bucket(_make_ar(16, has_live_rows=True))  # 128 KiB (< 1 MiB)
    b_mid = _bucket(_make_ar(32, has_live_rows=True))  # 256 KiB (< 1 MiB)
    b_wide = _bucket(
        _make_ar(256, has_live_rows=True)
    )  # 2 MiB (>= 1 MiB -> trimmed_wide!)
    b_ch2 = _bucket(_make_ar(16, has_live_rows=True, max_concurrent_channels=2))
    assert b_small.varying_knobs == ("blocks",)
    assert b_small.identity == b_mid.identity
    assert b_small.identity != b_wide.identity
    assert b_small.identity != b_ch2.identity


def test_collective_bucket_rejects_string_or_bytes_varying_knobs():
    with pytest.raises(TypeError, match="not str/bytes"):
        CollectiveBucket(
            identity={"op": "ar"},
            size_bytes=1024,
            limit=8,
            grid=CollectiveGrid(upper_bytes=1024, band=5),
            varying_knobs="blocks",
        )
    with pytest.raises(TypeError, match="not str/bytes"):
        CollectiveBucket(
            identity={"op": "ar"},
            size_bytes=1024,
            limit=8,
            grid=CollectiveGrid(upper_bytes=1024, band=5),
            varying_knobs=b"blocks",
        )


def test_pcie_collective_tuning_contract_bucket_family_identity():
    from b12x.comm.pcie._collective_tuning import (
        CollectiveConfig,
        CollectiveQuery,
        TUNING,
    )
    from b12x.preparation._collective import _grid_family_identity

    def _make_agh(tokens: int) -> CollectiveQuery:
        local_heads = 8
        head_dim = 128
        call = {
            "dtype": "torch.bfloat16",
            "shape": (tokens, local_heads, head_dim),
            "stride": (local_heads * head_dim, head_dim, 1),
            "out_shape": (tokens, 4 * local_heads, head_dim),
            "out_stride": (4 * local_heads * head_dim, head_dim, 1),
            "gather_transport": "barrier",
            "disjoint_output": True,
            "word_aligned": True,
            "pack_aligned": True,
            "has_gate": False,
            "rank_major_out": False,
            "gather_pull": False,
            "gather_twohop": False,
        }
        setup = {
            "total_heads": 4 * local_heads,
            "query_head_dim": head_dim,
            "slot_bytes": 4096,
            "head_dim": head_dim,
            "exchange_offset": 0,
            "exchange_counter_offset": 0,
            "signal_words": 16,
            "max_batch_size": 64,
            "max_concurrent_channels": 1,
        }
        return CollectiveQuery(
            operation="all_gather_heads",
            world_size=4,
            rank=0,
            alternatives=FrozenMapping(
                {
                    "dcp_a2a": FrozenMapping(
                        {
                            "surface": "DcpA2A.all_gather_heads",
                            "topology": "staged",
                            "call": FrozenMapping(call),
                            "setup": FrozenMapping(setup),
                        }
                    )
                }
            ),
            default=CollectiveConfig(implementation="dcp_a2a", threads=128, blocks=16),
        )

    b_anchor = TUNING.collective_bucket(_make_agh(8))
    b_member = TUNING.collective_bucket(_make_agh(10))
    assert b_anchor is not None and b_member is not None
    assert b_anchor.identity == b_member.identity
    assert b_anchor.varying_knobs == ("blocks",)

    # Different block-count eligible sets project to the same calibration family.
    with_blocks_a = CollectiveBucket(
        identity={
            "bucket": b_anchor.identity,
            "eligible": (
                FrozenMapping(
                    {"implementation": "dcp_a2a", "threads": 128, "blocks": 8}
                ),
                FrozenMapping(
                    {"implementation": "dcp_a2a", "threads": 128, "blocks": 16}
                ),
            ),
        },
        size_bytes=b_anchor.size_bytes,
        limit=b_anchor.limit,
        grid=b_anchor.grid,
        varying_knobs=b_anchor.varying_knobs,
    )
    with_blocks_b = CollectiveBucket(
        identity={
            "bucket": b_member.identity,
            "eligible": (
                FrozenMapping(
                    {"implementation": "dcp_a2a", "threads": 128, "blocks": 8}
                ),
                FrozenMapping(
                    {"implementation": "dcp_a2a", "threads": 128, "blocks": 16}
                ),
                FrozenMapping(
                    {"implementation": "dcp_a2a", "threads": 128, "blocks": 32}
                ),
            ),
        },
        size_bytes=b_member.size_bytes,
        limit=b_member.limit,
        grid=b_member.grid,
        varying_knobs=b_member.varying_knobs,
    )
    assert _grid_family_identity(with_blocks_a) == _grid_family_identity(with_blocks_b)
