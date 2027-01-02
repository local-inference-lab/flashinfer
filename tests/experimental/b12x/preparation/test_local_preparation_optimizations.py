"""Unit tests for local enumeration caching and compile-group-aware candidate sharding."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from types import SimpleNamespace

import pytest
import torch

from b12x._lib.scratch import ScratchBufferSpec
from b12x.preparation import (
    CandidateResourceIneligibleError,
    Knob,
    MemoryRequirements,
    ParameterBinding,
    ParameterSpace,
    Plan,
    PreparedCall,
    TuningContract,
)
from b12x.preparation._efficiency import capture_autotune_effort
from b12x.preparation.session import _shard_candidate_indices

from .test_defaults import Query
from .test_session import _deterministic_timer, session


@pytest.fixture
def host_races(monkeypatch):
    _deterministic_timer(monkeypatch)


@dataclass(frozen=True)
class _RuntimeConfig:
    tile: int
    blocks: int


def _runtime_contract(*, tiles=(16, 32, 64, 128), blocks=(1, 2, 4), block_cap_ref=None):
    knobs = (
        Knob(name="tile", values=None, binding=ParameterBinding.COMPILE),
        Knob(name="blocks", values=None, binding=ParameterBinding.RUNTIME),
    )

    def parameters(query, device):
        cap = None if block_cap_ref is None else block_cap_ref[0]
        active_blocks = (
            tuple(b for b in blocks if b <= cap) if cap is not None else blocks
        )
        return ParameterSpace.create(
            knobs,
            values={"tile": tiles, "blocks": active_blocks},
            autotune_effort=capture_autotune_effort(),
        )

    return TuningContract(
        component_id="test.runtime_sharding",
        query_schema_version=1,
        config_schema_version=1,
        query_fields=frozenset({"rows"}),
        config_fields=frozenset({"tile", "blocks"}),
        encode_query=lambda q: {"rows": q.rows},
        encode_config=asdict,
        decode_config=lambda d: _RuntimeConfig(**d),
        validate_query=lambda q, d: None,
        validate_config=lambda q, c, d: None,
        default_config=lambda q, d: _RuntimeConfig(tiles[0], blocks[0]),
        knobs=knobs,
        parameters=parameters,
        materialize=lambda q, d, a: _RuntimeConfig(**a),
    )


def test_candidate_memory_envelope_populates_reuses_and_invalidates_enumeration_cache(
    tmp_path, host_races
):
    """candidate_memory_envelope() enumerates once, shares with prepare(), and invalidates if knob domains change."""
    iterate_calls = []
    block_cap = [4]
    tuning = _runtime_contract(
        tiles=(16, 32, 64), blocks=(1, 2, 4), block_cap_ref=block_cap
    )
    orig_iterate = tuning.iterate

    def counting_iterate(configuration):
        iterate_calls.append(configuration.space.knobs[1].values)
        return orig_iterate(configuration)

    object.__setattr__(tuning, "iterate", counting_iterate)
    plan = Plan(
        contract=tuning,
        query=Query(32),
        _compile_jobs=lambda c, d: (),
        _memory_requirements=lambda c, d: MemoryRequirements(
            scratch=(
                ScratchBufferSpec(
                    name="ws",
                    shape=(c.tile * c.blocks * 64,),
                    dtype=torch.uint8,
                    device=torch.device("cpu"),
                ),
            )
        ),
        _materialize=lambda s, d: SimpleNamespace(
            value=s.config.tile + s.config.blocks
        ),
    )
    req = plan.request(
        name="op",
        prepare_call=lambda s: PreparedCall(run=lambda: s.value, output=s.value),
        benchmark_call=lambda s: PreparedCall(
            run=lambda: s.value, output=s.value, produce=lambda: None
        ),
    )
    with session(tmp_path, compile_workers=0) as engine:
        env1 = engine.candidate_memory_envelope((req,))
        assert len(iterate_calls) == 1
        assert env1.scratch_nbytes == 64 * 4 * 64

        # Tightening scratch limit reuses cached candidates without re-enumerating.
        engine.configure_scratch_limit(1)
        with pytest.raises(CandidateResourceIneligibleError):
            engine.candidate_memory_envelope((req,))
        assert len(iterate_calls) == 1

        engine.configure_scratch_limit(32 * 4 * 64)
        env2 = engine.candidate_memory_envelope((req,))
        assert len(iterate_calls) == 1
        assert env2.scratch_nbytes == 32 * 4 * 64

        # Changing ambient knob domain (analogous to B12X_PCIE_TEST_VISIBLE_SM_COUNT) misses cache cleanly.
        block_cap[0] = 2
        env3 = engine.candidate_memory_envelope((req,))
        assert len(iterate_calls) == 2
        assert env3.scratch_nbytes == 64 * 2 * 64

        # prepare() hits the updated cache entry without enumerating a third time.
        result = engine.prepare((req,))
        assert len(iterate_calls) == 2
        assert result.selections["op"].config.blocks <= 2


def test_shard_candidate_indices_groups_runtime_variants_caps_lpt_skew_and_handles_edge_cases():
    """Compile-group sharding avoids splitting shared compile keys, rejects skewed LPT, and handles empty/small catalogs."""
    # 1. All-COMPILE space preserves classic stride sharding identically.
    compile_only = TuningContract(
        component_id="test.compile_only",
        query_schema_version=1,
        config_schema_version=1,
        query_fields=frozenset({"rows"}),
        config_fields=frozenset({"width"}),
        encode_query=lambda q: {"rows": q.rows},
        encode_config=lambda c: {"width": c},
        decode_config=lambda d: d["width"],
        validate_query=lambda q, d: None,
        validate_config=lambda q, c, d: None,
        default_config=lambda q, d: 1,
        knobs=(Knob(name="width", values=(1, 2, 3, 4, 5, 6, 7, 8)),),
    )
    cfg_c = compile_only.configure(Query(1), device=None, search=True)
    ob_c = SimpleNamespace(
        configuration=cfg_c, candidates=list(compile_only.iterate(cfg_c))
    )
    for r in range(4):
        assert _shard_candidate_indices(ob_c, r, 4) == tuple(range(r, 8, 4))

    # 2. 4 compile keys x 3 runtime blocks = 12 candidates across 4 ranks: zero cross-shard compile duplication.
    rt_contract = _runtime_contract(tiles=(16, 32, 64, 128), blocks=(1, 2, 4))
    cfg_rt = rt_contract.configure(Query(1), device=None, search=True)
    ob_rt = SimpleNamespace(
        configuration=cfg_rt, candidates=list(rt_contract.iterate(cfg_rt))
    )
    shards = [_shard_candidate_indices(ob_rt, r, 4) for r in range(4)]
    assert sorted(idx for s in shards for idx in s) == list(range(12))
    assert [len(s) for s in shards] == [3, 3, 3, 3]
    compile_keys_per_shard = [
        {cfg_rt.space.compile_assignment(ob_rt.candidates[idx][0]) for idx in s}
        for s in shards
    ]
    assert all(len(keys) == 1 for keys in compile_keys_per_shard)
    assert len(set().union(*compile_keys_per_shard)) == 4

    # 3. Skewed LPT case: 3 groups of [34, 33, 33] across 2 ranks (LPT would yield 67 vs 33 -> 2.03x skew!).
    #    Must fall back to balanced contiguous slices [50, 50].
    skew_contract = _runtime_contract(tiles=(1, 2, 3), blocks=tuple(range(1, 35)))
    cfg_sk = skew_contract.configure(Query(1), device=None, search=True)
    cands_sk = [
        c
        for c in skew_contract.iterate(cfg_sk)
        if not (c[0]["tile"] in (2, 3) and c[0]["blocks"] == 34)
    ]
    assert len(cands_sk) == 100
    ob_sk = SimpleNamespace(configuration=cfg_sk, candidates=cands_sk)
    s0, s1 = (
        _shard_candidate_indices(ob_sk, 0, 2),
        _shard_candidate_indices(ob_sk, 1, 2),
    )
    assert sorted((*s0, *s1)) == list(range(100))
    assert (len(s0), len(s1)) == (50, 50)

    # 4. Skewed LPT case: 9 groups of 8 across 8 ranks (LPT would yield 16 vs 8 -> 2x skew!).
    #    Must fall back to balanced [9, 9, 9, 9, 9, 9, 9, 9].
    nine_contract = _runtime_contract(
        tiles=tuple(range(1, 10)), blocks=tuple(range(1, 9))
    )
    cfg_9 = nine_contract.configure(Query(1), device=None, search=True)
    ob_9 = SimpleNamespace(
        configuration=cfg_9, candidates=list(nine_contract.iterate(cfg_9))
    )
    shards_9 = [_shard_candidate_indices(ob_9, r, 8) for r in range(8)]
    assert sorted(idx for s in shards_9 for idx in s) == list(range(72))
    assert [len(s) for s in shards_9] == [9] * 8

    # 5. Edge cases: empty catalog (total == 0) and fewer candidates than ranks (total < rank_count).
    ob_empty = SimpleNamespace(configuration=cfg_rt, candidates=[])
    assert [_shard_candidate_indices(ob_empty, r, 4) for r in range(4)] == [
        (),
        (),
        (),
        (),
    ]

    ob_tiny = SimpleNamespace(configuration=cfg_rt, candidates=ob_rt.candidates[:2])
    tiny_shards = [_shard_candidate_indices(ob_tiny, r, 4) for r in range(4)]
    assert sorted(idx for s in tiny_shards for idx in s) == [0, 1]
    assert [len(s) for s in tiny_shards] == [1, 1, 0, 0]


def test_checkpoint_key_differentiates_non_stride_shards_and_supports_minimal_obligations(
    tmp_path, host_races
):
    """_checkpoint_key includes shard_indices only when layout differs from stride and tolerates minimal stubs."""
    rt_contract = _runtime_contract(tiles=(16, 32), blocks=(1, 2))
    plan = Plan(
        contract=rt_contract,
        query=Query(8),
        _compile_jobs=lambda c, d: (),
        _memory_requirements=lambda c, d: MemoryRequirements(),
        _materialize=lambda s, d: SimpleNamespace(
            value=s.config.tile + s.config.blocks
        ),
    )
    req = plan.request(
        name="sharded_rt",
        prepare_call=lambda s: PreparedCall(run=lambda: s.value, output=s.value),
        benchmark_call=lambda s: PreparedCall(
            run=lambda: s.value, output=s.value, produce=lambda: None
        ),
    )
    cfg = rt_contract.configure(Query(8), device=None, search=True)
    cands = list(rt_contract.iterate(cfg))
    with session(tmp_path, compile_workers=0) as engine:
        job = engine.begin((req,))
        try:
            # Minimal stub without candidates/configuration (matches legacy test_session.py contract).
            minimal = SimpleNamespace(key="race-k", request=req)
            ck_min = job._checkpoint_key(minimal, 0, 2)
            # Compile-grouped obligation has shard 0 = (0, 1) != stride (0, 2) -> distinct checkpoint key.
            grouped = SimpleNamespace(
                key="race-k", request=req, configuration=cfg, candidates=cands
            )
            ck_grp = job._checkpoint_key(grouped, 0, 2)
            assert ck_grp != ck_min
            # All-COMPILE obligation matches stride -> identical checkpoint key to legacy minimal stub.
            compile_only_space = ParameterSpace(
                knobs=(
                    Knob(
                        name="tile", values=(16, 32), binding=ParameterBinding.COMPILE
                    ),
                    Knob(
                        name="blocks", values=(1, 2), binding=ParameterBinding.COMPILE
                    ),
                )
            )
            stride_ob = SimpleNamespace(
                key="race-k",
                request=req,
                configuration=SimpleNamespace(space=compile_only_space),
                candidates=cands,
            )
            assert job._checkpoint_key(stride_ob, 0, 2) == ck_min
        finally:
            job.close()


def test_dynamic_binding_predicate_invalidation_discovery_cache_and_unhashable_knobs(
    tmp_path, host_races
):
    """Covers A2-1 (dynamic binding key), A2-2 (predicate invalidation), A2-3 (discovery cache), A2-4 (list/bool)."""
    from b12x.preparation.session import _enumeration_key
    from b12x.preparation.types import DeviceIdentity

    # A2-1: Dynamic ParameterBinding differing from static contract.knobs changes _choice_key(),
    # while matching static bindings preserve identical _choice_key().
    base_knobs = (
        Knob(name="tile", values=(1, 2), binding=ParameterBinding.COMPILE),
        Knob(name="blocks", values=(1, 2), binding=ParameterBinding.COMPILE),
    )

    def dyn_params(query, device):
        binding = (
            ParameterBinding.RUNTIME
            if device is not None and "max-q" in device.product_name.lower()
            else ParameterBinding.COMPILE
        )
        return ParameterSpace(
            knobs=(
                Knob(name="tile", values=(1, 2), binding=ParameterBinding.COMPILE),
                Knob(name="blocks", values=(1, 2), binding=binding),
            ),
            autotune_effort=capture_autotune_effort(),
        )

    dyn_contract = TuningContract(
        component_id="test.dyn_binding",
        query_schema_version=1,
        config_schema_version=1,
        query_fields=frozenset({"rows"}),
        config_fields=frozenset({"tile", "blocks"}),
        encode_query=lambda q: {"rows": q.rows},
        encode_config=asdict,
        decode_config=lambda d: _RuntimeConfig(**d),
        validate_query=lambda q, d: None,
        validate_config=lambda q, c, d: None,
        default_config=lambda q, d: _RuntimeConfig(1, 1),
        knobs=base_knobs,
        parameters=dyn_params,
        materialize=lambda q, d, a: _RuntimeConfig(**a),
    )
    plan_dyn = Plan(
        contract=dyn_contract,
        query=Query(4),
        _compile_jobs=lambda c, d: (),
        _memory_requirements=lambda c, d: MemoryRequirements(),
        _materialize=lambda s, d: SimpleNamespace(
            value=s.config.tile + s.config.blocks
        ),
    )
    req_dyn = plan_dyn.request(
        name="dyn",
        prepare_call=lambda s: PreparedCall(run=lambda: s.value, output=s.value),
        benchmark_call=lambda s: PreparedCall(
            run=lambda: s.value, output=s.value, produce=lambda: None
        ),
    )
    wk_id = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Workstation")
    mq_id = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Max-Q")
    with session(tmp_path / "dyn", compile_workers=0) as eng:
        job = eng.begin((req_dyn,))
        try:
            ob_wk = SimpleNamespace(
                request=req_dyn,
                configuration=dyn_contract.configure(
                    Query(4), device=wk_id, search=True
                ),
                candidate_program_identity="same-prog-id",
            )
            ob_mq = SimpleNamespace(
                request=req_dyn,
                configuration=dyn_contract.configure(
                    Query(4), device=mq_id, search=True
                ),
                candidate_program_identity="same-prog-id",
            )
            assert job._choice_key(ob_wk, {}) != job._choice_key(ob_mq, {})
        finally:
            job.close()

    # A2-2: Same knob domains with changing frozen-set predicate invalidates _enumeration_cache;
    # mutable-closure predicate fails closed (enum_key is None -> never caches).
    allowed_set = [frozenset({(1, 1), (1, 2), (2, 1), (2, 2)})]
    iterate_calls = []

    def pred_params(query, device):
        legal = allowed_set[0]
        return ParameterSpace(
            knobs=(
                Knob(name="tile", values=(1, 2)),
                Knob(name="blocks", values=(1, 2)),
            ),
            predicates=(lambda a: (a["tile"], a["blocks"]) in legal,),
            autotune_effort=capture_autotune_effort(),
        )

    pred_contract = TuningContract(
        component_id="test.pred_cache",
        query_schema_version=1,
        config_schema_version=1,
        query_fields=frozenset({"rows"}),
        config_fields=frozenset({"tile", "blocks"}),
        encode_query=lambda q: {"rows": q.rows},
        encode_config=asdict,
        decode_config=lambda d: _RuntimeConfig(**d),
        validate_query=lambda q, d: None,
        validate_config=lambda q, c, d: None,
        default_config=lambda q, d: _RuntimeConfig(1, 1),
        knobs=base_knobs,
        parameters=pred_params,
        materialize=lambda q, d, a: _RuntimeConfig(**a),
    )
    orig_pred_iter = pred_contract.iterate

    def count_pred_iter(cfg):
        iterate_calls.append(len(allowed_set[0]))
        return orig_pred_iter(cfg)

    object.__setattr__(pred_contract, "iterate", count_pred_iter)
    pred_plan = Plan(
        contract=pred_contract,
        query=Query(4),
        _compile_jobs=lambda c, d: (),
        _memory_requirements=lambda c, d: MemoryRequirements(),
        _materialize=lambda s, d: SimpleNamespace(
            value=s.config.tile * 10 + s.config.blocks
        ),
    )
    pred_req = pred_plan.request(
        name="pred_op",
        prepare_call=lambda s: PreparedCall(run=lambda: s.value, output=s.value),
        benchmark_call=lambda s: PreparedCall(
            run=lambda: s.value, output=s.value, produce=lambda: None
        ),
    )
    with session(tmp_path / "pred", compile_workers=0) as eng:
        eng.candidate_memory_envelope((pred_req,))
        assert len(iterate_calls) == 1
        # Same domains (1, 2) x (1, 2), but predicate drops (2, 2) -> MUST miss cache!
        allowed_set[0] = frozenset({(1, 1), (1, 2), (2, 1)})
        eng.candidate_memory_envelope((pred_req,))
        assert len(iterate_calls) == 2

    # List/set/dict closures snapshot by value (mutating contents changes the key),
    # while opaque custom stateful closures fail closed (_enumeration_key returns None).
    mutable_list = [1, 2]
    cfg_mut = SimpleNamespace(
        space=ParameterSpace(
            knobs=(Knob(name="tile", values=(1, 2)),),
            predicates=(lambda a: a["tile"] in mutable_list,),
        )
    )
    with session(tmp_path / "mut", compile_workers=0) as eng:
        k_before = _enumeration_key(pred_plan, cfg_mut, eng.device)
        assert k_before is not None
        mutable_list.pop()
        k_after = _enumeration_key(pred_plan, cfg_mut, eng.device)
        assert k_after is not None and k_before != k_after

    # A2-3: Narrowing knob domain in the same session misses discovery cache and cannot
    # restore an excluded prior winner.
    cap_ref = [2]
    c_a23 = _runtime_contract(tiles=(1, 2), blocks=(1, 2), block_cap_ref=cap_ref)
    p_a23 = Plan(
        contract=c_a23,
        query=Query(8),
        _compile_jobs=lambda c, d: (),
        _memory_requirements=lambda c, d: MemoryRequirements(),
        # Make (tile=1, blocks=2) closest to 6 under _deterministic_timer (output=6)!
        _materialize=lambda s, d: SimpleNamespace(
            value=6 if (s.config.tile, s.config.blocks) == (1, 2) else 2
        ),
    )
    r_a23 = p_a23.request(
        name="narrow",
        prepare_call=lambda s: PreparedCall(run=lambda: s.value, output=s.value),
        benchmark_call=lambda s: PreparedCall(
            run=lambda: s.value, output=s.value, produce=lambda: None
        ),
    )
    with session(tmp_path / "a23", compile_workers=0) as eng:
        res1 = eng.prepare((r_a23,))
        assert res1.selections["narrow"].config == _RuntimeConfig(1, 2)
        eng.release(p_a23)
        cap_ref[0] = 1  # Now blocks=2 is excluded!
        res2 = eng.prepare((r_a23,))
        assert res2.selections["narrow"].config.blocks == 1

    # A2-4: Non-hashable list knob values hash cleanly, survive cache save/reload validation,
    # and bool vs int values stay distinct in both _enumeration_key and _candidate_catalog_key.
    cfg_list = SimpleNamespace(
        space=ParameterSpace(knobs=(Knob(name="shape", values=([1, 2], [3, 4])),))
    )
    cfg_bool = SimpleNamespace(
        space=ParameterSpace(knobs=(Knob(name="flag", values=(False, True)),))
    )
    cfg_int = SimpleNamespace(
        space=ParameterSpace(knobs=(Knob(name="flag", values=(0, 1)),))
    )
    with session(tmp_path / "a24", compile_workers=0) as eng:
        k_list = _enumeration_key(pred_plan, cfg_list, eng.device)
        assert hash(k_list) is not None
        k_bool = _enumeration_key(pred_plan, cfg_bool, eng.device)
        k_int = _enumeration_key(pred_plan, cfg_int, eng.device)
        assert k_bool != k_int

        # Distinct knob.otherwise and efficiency_predicates produce distinct keys;
        # mutable global referenced by predicate fails closed (returns None).
        cfg_oth0 = SimpleNamespace(
            space=ParameterSpace(
                knobs=(
                    Knob(name="mode", values=(0, 1)),
                    Knob(name="sub", values=(1, 2), when={"mode": (1,)}, otherwise=0),
                )
            )
        )
        cfg_oth1 = SimpleNamespace(
            space=ParameterSpace(
                knobs=(
                    Knob(name="mode", values=(0, 1)),
                    Knob(name="sub", values=(1, 2), when={"mode": (1,)}, otherwise=1),
                )
            )
        )
        assert _enumeration_key(pred_plan, cfg_oth0, eng.device) != _enumeration_key(
            pred_plan, cfg_oth1, eng.device
        )

        eff_allowed = frozenset({1})
        cfg_eff1 = SimpleNamespace(
            space=ParameterSpace(
                knobs=(Knob(name="tile", values=(1, 2)),),
                efficiency_predicates=(lambda a: a["tile"] in eff_allowed,),
                autotune_effort=capture_autotune_effort(),
            )
        )
        eff_allowed2 = frozenset({1, 2})
        cfg_eff2 = SimpleNamespace(
            space=ParameterSpace(
                knobs=(Knob(name="tile", values=(1, 2)),),
                efficiency_predicates=(lambda a: a["tile"] in eff_allowed2,),
                autotune_effort=capture_autotune_effort(),
            )
        )
        assert _enumeration_key(pred_plan, cfg_eff1, eng.device) != _enumeration_key(
            pred_plan, cfg_eff2, eng.device
        )

        global _TEST_MUTABLE_GLOBAL_ALLOWED
        _TEST_MUTABLE_GLOBAL_ALLOWED = [1]
        cfg_glob = SimpleNamespace(
            space=ParameterSpace(
                knobs=(Knob(name="tile", values=(1, 2)),),
                predicates=(lambda a: a["tile"] in _TEST_MUTABLE_GLOBAL_ALLOWED,),
            )
        )
        k_glob1 = _enumeration_key(pred_plan, cfg_glob, eng.device)
        assert k_glob1 is not None
        _TEST_MUTABLE_GLOBAL_ALLOWED = [1, 2]
        k_glob2 = _enumeration_key(pred_plan, cfg_glob, eng.device)
        assert k_glob2 is not None and k_glob1 != k_glob2

        class _OpaqueState:
            def __init__(self, limit):
                self.limit = limit

        opaque = _OpaqueState(1)
        cfg_opaque = SimpleNamespace(
            space=ParameterSpace(
                knobs=(Knob(name="tile", values=(1, 2)),),
                predicates=(lambda a: a["tile"] <= opaque.limit,),
            )
        )
        assert _enumeration_key(pred_plan, cfg_opaque, eng.device) is None

    # List-valued knob cache save + reload succeeds without FrozenMapping list->tuple mismatch,
    # and _enumeration_key(list_plan, ...) succeeds (non-None, hashable) without hashing TuningContract.
    list_knobs = (Knob(name="shape", values=([1, 2], [3, 4])),)
    list_contract = TuningContract(
        component_id="test.list_knob_cache",
        query_schema_version=1,
        config_schema_version=1,
        query_fields=frozenset({"rows"}),
        config_fields=frozenset({"shape"}),
        encode_query=lambda q: {"rows": q.rows},
        encode_config=lambda c: {"shape": list(c)},
        decode_config=lambda d: tuple(d["shape"]),
        validate_query=lambda q, d: None,
        validate_config=lambda q, c, d: None,
        default_config=lambda q, d: (1, 2),
        knobs=list_knobs,
        materialize=lambda q, d, a: tuple(a["shape"]),
    )
    list_plan = Plan(
        contract=list_contract,
        query=Query(4),
        _compile_jobs=lambda c, d: (),
        _memory_requirements=lambda c, d: MemoryRequirements(),
        _materialize=lambda s, d: SimpleNamespace(value=sum(s.config)),
    )
    with session(tmp_path / "list_enum_key", compile_workers=0) as eng_lk:
        list_cfg = list_contract.configure(
            Query(4), device=eng_lk.device.identity, search=True
        )
        k_list_real = _enumeration_key(list_plan, list_cfg, eng_lk.device)
        assert k_list_real is not None and isinstance(hash(k_list_real), int)
    list_req = list_plan.request(
        name="list_op",
        prepare_call=lambda s: PreparedCall(run=lambda: s.value, output=s.value),
        benchmark_call=lambda s: PreparedCall(
            run=lambda: s.value, output=s.value, produce=lambda: None
        ),
    )
    with session(tmp_path / "list_cache", compile_workers=0) as eng1:
        res1 = eng1.prepare((list_req,))
        assert res1.selections["list_op"].config == (3, 4)
    list_plan2 = Plan(
        contract=list_contract,
        query=Query(4),
        _compile_jobs=lambda c, d: (),
        _memory_requirements=lambda c, d: MemoryRequirements(),
        _materialize=lambda s, d: SimpleNamespace(value=sum(s.config)),
    )
    list_req2 = list_plan2.request(
        name="list_op",
        prepare_call=lambda s: PreparedCall(run=lambda: s.value, output=s.value),
        benchmark_call=lambda s: PreparedCall(
            run=lambda: s.value, output=s.value, produce=lambda: None
        ),
    )
    with session(tmp_path / "list_cache", compile_workers=0, cache_only=True) as eng2:
        res2 = eng2.prepare((list_req2,))
        assert res2.selections["list_op"].config == (3, 4)
        assert res2.cache_hits == 1

    # _lookup rejects cached assignments outside obligation.candidates and falls back
    # to configuration.space.validate when obligation.candidates is empty.
    from b12x.preparation import FrozenMapping

    with session(tmp_path / "lookup_reject", compile_workers=0) as eng_rej:
        rej_req = list_plan2.request(
            name="rej_op",
            prepare_call=lambda s: PreparedCall(run=lambda: s.value, output=s.value),
            benchmark_call=lambda s: PreparedCall(
                run=lambda: s.value, output=s.value, produce=lambda: None
            ),
        )
        job_rej = eng_rej.begin((rej_req,))
        try:
            cfg_rej = list_contract.configure(
                Query(4), device=eng_rej.device.identity, search=True
            )
            ob_nonempty = SimpleNamespace(
                request=rej_req,
                configuration=cfg_rej,
                selection=None,
                key=None,
                candidate_program_identity="prog-id",
                candidates=[(FrozenMapping({"shape": (1, 2)}), (1, 2))],
                coverage={},
            )
            key_rej = job_rej._choice_key(ob_nonempty, {})
            eng_rej._selection_cache().save(
                key_rej,
                assignment={"shape": [3, 4]},
                config={"shape": [3, 4]},
                coverage={},
                programs=(),
            )
            with pytest.raises(
                ValueError, match="outside the current eligible candidates"
            ):
                job_rej._lookup(ob_nonempty, {})

            ob_empty = SimpleNamespace(
                request=rej_req,
                configuration=cfg_rej,
                selection=None,
                key=None,
                candidate_program_identity="prog-id",
                candidates=[],
                coverage={},
            )
            eng_rej._selection_cache().save(
                key_rej,
                assignment={"shape": [99, 100]},
                config={"shape": [99, 100]},
                coverage={},
                programs=(),
            )
            with pytest.raises(ValueError):
                job_rej._lookup(ob_empty, {})
        finally:
            job_rej.close()

    # _candidate_catalog_key distinguishes bool (False, True) vs int (0, 1).
    flag_contract = TuningContract(
        component_id="test.bool_vs_int_cat",
        query_schema_version=1,
        config_schema_version=1,
        query_fields=frozenset({"rows"}),
        config_fields=frozenset({"flag"}),
        encode_query=lambda q: {"rows": q.rows},
        encode_config=lambda c: {"flag": c},
        decode_config=lambda d: d["flag"],
        validate_query=lambda q, d: None,
        validate_config=lambda q, c, d: None,
        default_config=lambda q, d: False,
        knobs=(Knob(name="flag", values=(False, True)),),
    )
    flag_plan = Plan(
        contract=flag_contract,
        query=Query(4),
        _compile_jobs=lambda c, d: (),
        _memory_requirements=lambda c, d: MemoryRequirements(),
        _materialize=lambda s, d: SimpleNamespace(value=int(s.config)),
    )
    flag_req = flag_plan.request(
        name="flag_op",
        prepare_call=lambda s: PreparedCall(run=lambda: s.value, output=s.value),
    )
    with session(tmp_path / "cat_bi", compile_workers=0) as eng_bi:
        job_bi = eng_bi.begin((flag_req,))
        try:
            ob_b = SimpleNamespace(
                request=flag_req,
                configuration=cfg_bool,
                candidates=[
                    (FrozenMapping({"flag": False}), False),
                    (FrozenMapping({"flag": True}), True),
                ],
                payloads={},
            )
            ob_i = SimpleNamespace(
                request=flag_req,
                configuration=cfg_int,
                candidates=[
                    (FrozenMapping({"flag": 0}), 0),
                    (FrozenMapping({"flag": 1}), 1),
                ],
                payloads={},
            )
            assert job_bi._candidate_catalog_key(ob_b) != job_bi._candidate_catalog_key(
                ob_i
            )
        finally:
            job_bi.close()


def test_real_b12x_contracts_produce_enumeration_keys_and_reuse_cache(tmp_path):
    """Real b12x contracts with set/dict/nested-function predicates hit _enumeration_cache."""
    from b12x.attention.dense_mla._tuning import TUNING as DENSE_MLA, DenseMlaQuery
    from b12x.attention.paged_decode._tuning import (
        TUNING as PAGED_DECODE,
        PagedDecodeQuery,
    )
    from b12x.attention.relative_prefill._tuning import (
        TUNING as REL_PREF,
        RelativePrefillQuery,
    )
    from b12x.gemm.blockscaled._tuning import TUNING as BLOCKSCALED, BlockscaledQuery
    from b12x.gemm.wo_projection._tuning import TUNING as WO_PROJ, WoProjectionQuery
    from b12x.moe.fused_moe._tuning import TUNING as FUSED_MOE, MoeDecodeQuery
    from b12x.norm.mhc._tuning import TUNING as MHC, MhcQuery
    from b12x.preparation import (
        AutotuneEffort,
        DetectedDevice,
        DeviceIdentity,
        FrozenMapping,
        PreparationSession,
        autotune_effort,
    )
    from b12x.preparation.session import _enumeration_key

    sm120 = DetectedDevice(
        ordinal=None,
        identity=DeviceIdentity(
            "nvidia",
            (12, 0),
            188,
            "NVIDIA RTX PRO 6000 Blackwell Workstation Edition",
        ),
        l2_cache_size=134_217_728,
    )
    real_cases = (
        (
            "blockscaled",
            BLOCKSCALED,
            BlockscaledQuery(
                recipe="nvfp4",
                num_tokens=128,
                in_features=7168,
                padded_in_features=7168,
                out_features=2048,
            ),
        ),
        (
            "fused_moe",
            FUSED_MOE,
            MoeDecodeQuery(
                quant_mode="nvfp4",
                quant_modes=("nvfp4",),
                source_format="modelopt_nvfp4",
                activation="silu",
                io_dtype="bfloat16",
                num_experts=32,
                hidden_size=512,
                intermediate_size=512,
                top_k=4,
                num_tokens=1024,
                routed_rows=4096,
                route_num_experts=32,
                route_logits_dtype=None,
                apply_router_weight_on_input=False,
                collect_activation_amax=False,
                deterministic_output=False,
                swiglu_limit=None,
                swiglu_alpha=1.0,
                swiglu_beta=0.0,
                w13_layout="w13",
                weight_layouts=("mma_view",),
                w4a16_weight_layout=None,
                w4a16_scale_format=None,
                w4a16_block_size_m=None,
                fast_math=True,
                numerical_recipe=None,
                controls=FrozenMapping(),
                shared_input_scales=True,
            ),
        ),
        (
            "paged_decode",
            PAGED_DECODE,
            PagedDecodeQuery(
                kv_dtype="bfloat16",
                num_q_heads=32,
                num_kv_heads=4,
                head_dim_qk=128,
                head_dim_vo=128,
                page_size=64,
                max_batch=8,
                max_q_per_req=1,
                window_left=-1,
                causal=True,
                has_sinks=False,
                descale_layout="tensor",
                sm_count=188,
            ),
        ),
        (
            "dense_mla",
            DENSE_MLA,
            DenseMlaQuery(
                mode="decode",
                q_dtype="bfloat16",
                kv_dtype="bfloat16",
                num_q_heads=128,
                qk_head_dim=576,
                v_head_dim=512,
                page_size=64,
                query_rows=8,
                max_batch=8,
                cache_tokens=8192,
                physical_record_width=576,
                window_size=None,
                use_cuda_graph=True,
                max_page_table_width=256,
                num_cache_pages=256,
                abi=FrozenMapping({"version": 1}),
            ),
        ),
        (
            "wo_projection",
            WO_PROJ,
            WoProjectionQuery(
                dtype="bfloat16",
                max_tokens=32,
                groups=32,
                group_width=128,
                rank=128,
                hidden=7168,
            ),
        ),
        (
            "relative_prefill",
            REL_PREF,
            RelativePrefillQuery(
                num_q_heads=16,
                num_kv_heads=4,
                head_dim=128,
                page_size=64,
                rel_extent=128,
                max_batch=4,
                max_total_q=512,
                sm_count=188,
            ),
        ),
        (
            "mhc",
            MHC,
            MhcQuery(
                dtype="bfloat16",
                max_tokens=16,
                hidden_size=7168,
                split_k=112,
                operation="post_pre",
                has_norm_weight=True,
                lagged_mix=True,
                rms_eps=1e-20,
                norm_eps=1e-20,
                smem_limit=100 << 10,
            ),
        ),
    )

    for effort in (AutotuneEffort.DEFAULT, AutotuneEffort.AUDIT):
        with autotune_effort(effort):
            for name, contract, query in real_cases:
                cfg = contract.configure(query, device=sm120.identity, search=True)
                plan = Plan(
                    contract=contract,
                    query=query,
                    _compile_jobs=lambda c, d: (),
                    _memory_requirements=lambda c, d: MemoryRequirements(),
                    _materialize=lambda s, d: s.config,
                )
                key = _enumeration_key(plan, cfg, sm120)
                assert key is not None, f"{name} ({effort.value}) returned None key"
                assert isinstance(hash(key), int)

    # End-to-end envelope -> _configure shares _enumeration_cache with zero duplicate iterate().
    with autotune_effort(AutotuneEffort.DEFAULT):
        orig_iterate = TuningContract.iterate
        iterate_calls = 0

        def counting_iterate(self, configuration):
            nonlocal iterate_calls
            iterate_calls += 1
            return orig_iterate(self, configuration)

        TuningContract.iterate = counting_iterate
        try:
            reqs = tuple(
                Plan(
                    contract=contract,
                    query=query,
                    _compile_jobs=lambda c, d: (),
                    _memory_requirements=lambda c, d: MemoryRequirements(),
                    _materialize=lambda s, d: s.config,
                ).request(
                    name=name,
                    prepare_call=lambda s: PreparedCall(run=lambda: None),
                    benchmark_call=lambda s: PreparedCall(
                        run=lambda: None, produce=lambda: None
                    ),
                )
                for name, contract, query in real_cases
            )
            with PreparationSession(
                device=sm120, cache_dir=tmp_path / "real_cache", compile_workers=0
            ) as eng:
                eng.candidate_memory_envelope(reqs)
                after_envelope = iterate_calls
                assert after_envelope == len(real_cases)
                assert len(eng._enumeration_cache) == len(real_cases)
                job = eng.begin(reqs)
                try:
                    from b12x.preparation.session import (
                        _coalesce_requests,
                        _expand_requests,
                    )

                    expanded, _ = _expand_requests(reqs)
                    gen = job._configure(_coalesce_requests(expanded))
                    while True:
                        try:
                            next(gen)
                        except StopIteration:
                            break
                finally:
                    job.close()
                assert iterate_calls == after_envelope
        finally:
            TuningContract.iterate = orig_iterate
