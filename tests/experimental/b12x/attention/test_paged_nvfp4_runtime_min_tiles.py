# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit and SM12x CUDA tests for runtime-bound paged_nvfp4 min_tiles_per_split."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from b12x._lib.compiler import clear_compile_cache
from b12x.attention import paged_kv_write, paged_nvfp4
from b12x.attention.paged_nvfp4 import _preparation, _tuning
from b12x.preparation import (
    DeviceIdentity,
    FrozenMapping,
    ParameterBinding,
    PreparationSession,
    PreparedCall,
    autotune_effort,
)

from ..conftest import require_b12x
from .test_paged_nvfp4 import (
    _alloc_caches,
    _alloc_scratch,
    _dequant_nvfp4_block16,
    _prepare,
    _reference_attention,
)

SM121_48 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
SM120_170 = DeviceIdentity("nvidia", (12, 0), 170, "NVIDIA RTX 5090")
SM103_148 = DeviceIdentity("nvidia", (10, 3), 148, "NVIDIA B300")


def _query(**changes) -> _tuning.PagedNVFP4Query:
    return replace(
        _tuning.PagedNVFP4Query(
            kv_format="nvfp4_4o6k",
            num_q_heads=16,
            num_kv_heads=2,
            head_dim_qk=128,
            head_dim_vo=128,
            page_size=128,
            max_batch=1,
            max_q_per_req=16,
            window_left=-1,
            causal=True,
            has_sinks=False,
            sink_layout="head",
            has_factored_relative_bias=False,
            msa_block_sparse=False,
            autotune_effort="default",
        ),
        **changes,
    )


def test_min_tiles_per_split_contract_metadata_and_defaults():
    assert _tuning.TUNING.config_schema_version == 4
    assert _tuning.TUNING.candidate_contract_version == 6
    assert "min_tiles_per_split" in _tuning.TUNING.config_fields
    knobs_by_name = {k.name: k for k in _tuning.TUNING.knobs}
    mt_knob = knobs_by_name["min_tiles_per_split"]
    assert mt_knob.binding is ParameterBinding.RUNTIME
    assert dict(mt_knob.when) == {"split_kv": True}
    assert mt_knob.otherwise is None

    for page_size, head_dim, expected_default_mt in (
        (64, 128, 2),
        (64, 256, 4),
        (128, 128, 4),
        (128, 256, 8),
        (128, 512, 8),
    ):
        kv_format = "nvfp4_4o6kv" if head_dim >= 256 else "nvfp4_4o6k"
        q = _query(
            kv_format=kv_format,
            head_dim_qk=head_dim,
            head_dim_vo=head_dim,
            page_size=page_size,
            autotune_effort="off",
        )
        for device in (SM121_48, SM120_170, SM103_148):
            cfg = _tuning.default_config(q, device)
            assert cfg.split_kv is True
            assert cfg.min_tiles_per_split == expected_default_mt
            _tuning.validate_config(q, cfg, device)
            assert [c for _, c in _tuning.TUNING.choices(q, device)] == [cfg]
            for effort in ("default", "audit"):
                eq = replace(q, autotune_effort=effort)
                choices = [c for _, c in _tuning.TUNING.choices(eq, device)]
                assert cfg in choices
                split_mts = {c.min_tiles_per_split for c in choices if c.split_kv}
                want_mts = (
                    set(_tuning.MIN_TILES_PER_SPLIT_CHOICES)
                    if effort == "audit"
                    else set(_tuning._DEFAULT_EFFORT_MIN_TILES_PER_SPLIT)
                )
                assert split_mts == want_mts
                assert {c.min_tiles_per_split for c in choices if not c.split_kv} == {0}

        cfg_none = _tuning.default_config(q, None)
        assert cfg_none.split_kv is False
        assert cfg_none.min_tiles_per_split == 0
        _tuning.validate_config(q, cfg_none, None)


def test_min_tiles_per_split_compile_job_and_scratch_dedup():
    q = _query(autotune_effort="audit")
    caps = paged_nvfp4.Caps(
        device="cuda:0",
        kv_format=q.kv_format,
        num_q_heads=q.num_q_heads,
        num_kv_heads=q.num_kv_heads,
        head_dim_qk=q.head_dim_qk,
        head_dim_vo=q.head_dim_vo,
        page_size=q.page_size,
        max_batch=q.max_batch,
        max_q_per_req=q.max_q_per_req,
    )
    with autotune_effort("audit"):
        plan = paged_nvfp4.plan(caps)
    detected = SimpleNamespace(ordinal=0, identity=SM121_48)

    choices = [c for _, c in _tuning.TUNING.choices(q, SM121_48)]
    same_stage_wf = [
        c
        for c in choices
        if c.split_kv and c.num_stages == 3 and c.work_slots == SM121_48.sm_count
    ]
    assert sorted(c.min_tiles_per_split for c in same_stage_wf) == list(
        _tuning.MIN_TILES_PER_SPLIT_CHOICES
    )
    assert len({_preparation._compile_key(q, c) for c in same_stage_wf}) == 1
    jobs = [plan._compile_jobs(c, detected) for c in same_stage_wf]
    assert all(j == jobs[0] for j in jobs)
    specs = [
        _preparation.scratch_specs(q, c, torch.device("cpu")) for c in same_stage_wf
    ]
    assert all(s == specs[0] for s in specs)


def test_min_tiles_per_split_validation_rejections():
    q = _query()
    with pytest.raises(ValueError, match="min_tiles_per_split"):
        _tuning.validate_config(
            q,
            _tuning.PagedNVFP4Config(
                stage_rows=32,
                num_stages=3,
                split_kv=True,
                work_slots=48,
                partial_rows_capacity=512,
                min_tiles_per_split=0,
            ),
            SM121_48,
        )
    with pytest.raises(ValueError, match="exceeds maximum"):
        _tuning.validate_config(
            q,
            _tuning.PagedNVFP4Config(
                stage_rows=32,
                num_stages=3,
                split_kv=True,
                work_slots=48,
                partial_rows_capacity=512,
                min_tiles_per_split=_tuning._MAX_MIN_TILES_PER_SPLIT + 1,
            ),
            SM121_48,
        )
    with pytest.raises(TypeError, match="min_tiles_per_split"):
        _tuning.validate_config(
            q,
            _tuning.PagedNVFP4Config(
                stage_rows=32,
                num_stages=3,
                split_kv=True,
                work_slots=48,
                partial_rows_capacity=512,
                min_tiles_per_split=True,  # type: ignore[arg-type]
            ),
            SM121_48,
        )
    with pytest.raises(ValueError, match="non-split"):
        _tuning.validate_config(
            q,
            _tuning.PagedNVFP4Config(
                stage_rows=32,
                num_stages=3,
                split_kv=False,
                work_slots=0,
                partial_rows_capacity=0,
                min_tiles_per_split=4,
            ),
            SM121_48,
        )
    with pytest.raises(ValueError, match="must be None when split_kv=False"):
        _tuning._materialize(
            q,
            SM121_48,
            FrozenMapping(
                {
                    "num_stages": 3,
                    "split_kv": False,
                    "split_wave_factor": None,
                    "min_tiles_per_split": 4,
                }
            ),
        )
    with pytest.raises(ValueError, match="requires an integer min_tiles_per_split"):
        _tuning._materialize(
            q,
            SM121_48,
            FrozenMapping(
                {
                    "num_stages": 3,
                    "split_kv": True,
                    "split_wave_factor": 2,
                    "min_tiles_per_split": None,
                }
            ),
        )
    with pytest.raises(ValueError, match="min_tiles_per_split must be one of"):
        _tuning._materialize(
            q,
            SM121_48,
            FrozenMapping(
                {
                    "num_stages": 3,
                    "split_kv": True,
                    "split_wave_factor": 2,
                    "min_tiles_per_split": 3,
                }
            ),
        )
    with pytest.raises(ValueError, match="config fields"):
        _tuning.PagedNVFP4Config.from_config(
            FrozenMapping(
                {
                    "stage_rows": 32,
                    "num_stages": 3,
                    "split_kv": True,
                    "work_slots": 48,
                    "partial_rows_capacity": 512,
                }
            )
        )


def _build_kv_inputs(
    *,
    kv_format: str,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    page_size: int,
    q_len: int,
    kv_len: int,
    device: torch.device,
    seed: int,
):
    torch.manual_seed(seed)
    num_pages = (kv_len + page_size - 1) // page_size
    writer = _prepare(
        paged_kv_write.plan(
            paged_kv_write.Caps(
                device=device,
                num_kv_heads=num_kv_heads,
                head_dim_k=head_dim,
                head_dim_v=head_dim,
                page_size=page_size,
                kv_dtype=kv_format,
            )
        ),
        device,
    )
    k_cache, k_scales, v_cache, v_scales = _alloc_caches(
        num_pages, page_size, num_kv_heads, head_dim, device
    )
    k_raw = (torch.randn(kv_len, num_kv_heads, head_dim, device=device) * 0.5).to(
        torch.bfloat16
    )
    v_raw = (torch.randn(kv_len, num_kv_heads, head_dim, device=device) * 0.5).to(
        torch.bfloat16
    )
    slots = torch.arange(kv_len, dtype=torch.int64, device=device)
    paged_kv_write.run(
        writer,
        key=k_raw,
        value=v_raw,
        k_cache=k_cache,
        k_scales=k_scales,
        v_cache=v_cache,
        v_scales=v_scales,
        slot_mapping=slots,
    )
    q = (torch.randn(q_len, num_q_heads, head_dim, device=device) * 0.5).to(
        torch.bfloat16
    )
    page_table = torch.arange(num_pages, dtype=torch.int32, device=device).unsqueeze(0)
    cache_seqlens = torch.tensor([kv_len], dtype=torch.int32, device=device)
    cu_seqlens_q = torch.tensor([0, q_len], dtype=torch.int32, device=device)
    return (
        q,
        k_cache,
        k_scales,
        v_cache,
        v_scales,
        page_table,
        cache_seqlens,
        cu_seqlens_q,
    )


@torch.no_grad()
@pytest.mark.parametrize(
    ("kv_format", "head_dim", "q_len", "kv_len"),
    [
        ("nvfp4_4o6k", 128, 16, 1024),
        ("nvfp4_4o6kv", 256, 4, 1024),
    ],
)
def test_runtime_min_tiles_zero_extra_compiles_parity_and_cudagraph(
    monkeypatch: pytest.MonkeyPatch,
    kv_format: str,
    head_dim: int,
    q_len: int,
    kv_len: int,
):
    device = require_b12x()
    num_q_heads, num_kv_heads, page_size = 16, 2, 128
    (
        q,
        k_cache,
        k_scales,
        v_cache,
        v_scales,
        page_table,
        cache_seqlens,
        cu_seqlens_q,
    ) = _build_kv_inputs(
        kv_format=kv_format,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        page_size=page_size,
        q_len=q_len,
        kv_len=kv_len,
        device=device,
        seed=901 + head_dim,
    )
    k_deq = _dequant_nvfp4_block16(k_cache, k_scales)
    v_deq = _dequant_nvfp4_block16(v_cache, v_scales)
    ref = _reference_attention(q, k_deq, v_deq, page_table, cache_seqlens, cu_seqlens_q)
    ref_norm = ref.float().norm().clamp_min(1e-6)

    caps = paged_nvfp4.Caps(
        device=device,
        kv_format=kv_format,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim_qk=head_dim,
        head_dim_vo=head_dim,
        page_size=page_size,
        max_batch=1,
        max_q_per_req=q_len,
    )
    base_plan = paged_nvfp4.plan(caps)
    detected_sm = int(torch.cuda.get_device_properties(device).multi_processor_count)
    dev_id = DeviceIdentity(
        "nvidia", torch.cuda.get_device_capability(device), detected_sm, "gpu"
    )
    base_cfg = _tuning.default_config(base_plan.query, dev_id)
    assert base_cfg.split_kv is True

    compile_calls = 0
    real_b12x_compile = _preparation.b12x_compile

    def _counting_compile(*args, **kwargs):
        nonlocal compile_calls
        compile_calls += 1
        return real_b12x_compile(*args, **kwargs)

    clear_compile_cache()
    _preparation.compile_paged_nvfp4.cache_clear()
    monkeypatch.setattr(_preparation, "b12x_compile", _counting_compile)

    try:
        with PreparationSession(
            device=device, autotune=False, compile_workers=0
        ) as sess:
            plans = {
                mt: paged_nvfp4.plan(
                    caps, override=replace(base_cfg, min_tiles_per_split=mt)
                )
                for mt in _tuning.MIN_TILES_PER_SPLIT_CHOICES
            }
            sess.prepare(
                tuple(
                    plan.request(
                        name=f"mt_{mt}",
                        prepare_call=lambda _s: PreparedCall(run=lambda: None),
                    )
                    for mt, plan in plans.items()
                )
            )
            sess.freeze()

            for mt, plan in plans.items():
                scratch = _alloc_scratch(plan, device)
                out = torch.empty_like(q)
                binding = paged_nvfp4.bind(
                    plan,
                    q=q,
                    k_cache=k_cache,
                    k_scales=k_scales,
                    v_cache=v_cache,
                    v_scales=v_scales,
                    page_table=page_table,
                    cache_seqlens=cache_seqlens,
                    cu_seqlens_q=cu_seqlens_q,
                    output=out,
                    scratch=scratch,
                )
                paged_nvfp4.run(binding)
                torch.cuda.synchronize(device)
                eager_out = out.clone()
                assert torch.isfinite(eager_out).all(), (
                    f"mt={mt} produced non-finite values"
                )
                rel_l2 = ((eager_out.float() - ref.float()).norm() / ref_norm).item()
                assert rel_l2 < 4e-2, f"mt={mt} rel_l2={rel_l2:.5f} exceeded tolerance"

                graph = torch.cuda.CUDAGraph()
                try:
                    out.fill_(float("nan"))
                    with torch.cuda.graph(graph):
                        paged_nvfp4.run(binding)
                    out.fill_(float("nan"))
                    for buf in scratch:
                        buf.fill_(0x7F)
                    graph.replay()
                    torch.cuda.synchronize(device)
                    assert torch.equal(out, eager_out)
                finally:
                    graph.reset()

        # Exactly 1 forward + 1 merge compilation across all 5 min_tiles_per_split values.
        assert compile_calls == 2
    finally:
        clear_compile_cache()
        _preparation.compile_paged_nvfp4.cache_clear()


@torch.no_grad()
def test_windowed_split_kv_large_min_tiles_override_no_overflow(tmp_path):
    """Windowed split-KV with max legal min_tiles_per_split must not overflow int32."""
    device = require_b12x()
    num_q_heads, num_kv_heads, head_dim, page_size = 16, 2, 128, 128
    q_len, kv_len, window_left = 1, 512, 128
    (
        q,
        k_cache,
        k_scales,
        v_cache,
        v_scales,
        page_table,
        cache_seqlens,
        cu_seqlens_q,
    ) = _build_kv_inputs(
        kv_format="nvfp4_4o6k",
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        page_size=page_size,
        q_len=q_len,
        kv_len=kv_len,
        device=device,
        seed=4321,
    )
    k_deq = _dequant_nvfp4_block16(k_cache, k_scales)
    v_deq = _dequant_nvfp4_block16(v_cache, v_scales)
    ref = _reference_attention(
        q,
        k_deq,
        v_deq,
        page_table,
        cache_seqlens,
        cu_seqlens_q,
        window_left=window_left,
    )
    ref_norm = ref.float().norm().clamp_min(1e-6)

    caps = paged_nvfp4.Caps(
        device=device,
        kv_format="nvfp4_4o6k",
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim_qk=head_dim,
        head_dim_vo=head_dim,
        page_size=page_size,
        max_batch=1,
        max_q_per_req=q_len,
        window_left=window_left,
    )
    override = _tuning.PagedNVFP4Config(
        stage_rows=32,
        num_stages=3,
        split_kv=True,
        work_slots=16,
        partial_rows_capacity=16,
        min_tiles_per_split=_tuning._MAX_MIN_TILES_PER_SPLIT,
    )
    with PreparationSession(
        device=device, autotune=False, compile_workers=0, cache_dir=tmp_path
    ) as sess:
        plan = paged_nvfp4.plan(caps, override=override)
        sess.prepare(
            (
                plan.request(
                    name="win_max_mt",
                    prepare_call=lambda _s: PreparedCall(run=lambda: None),
                ),
            )
        )
        sess.freeze()
        scratch = _alloc_scratch(plan, device)
        out = torch.full_like(q, float("nan"))
        binding = paged_nvfp4.bind(
            plan,
            q=q,
            k_cache=k_cache,
            k_scales=k_scales,
            v_cache=v_cache,
            v_scales=v_scales,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
            output=out,
            scratch=scratch,
        )
        paged_nvfp4.run(binding)
        torch.cuda.synchronize(device)
        assert torch.isfinite(out).all()
        assert out.abs().max().item() > 0.0
        rel_l2 = ((out.float() - ref.float()).norm() / ref_norm).item()
        assert rel_l2 < 4e-2, (
            f"windowed large-mt rel_l2={rel_l2:.5f} exceeded tolerance"
        )


@torch.no_grad()
def test_preparation_session_autotunes_min_tiles_per_split_end_to_end(tmp_path):
    device = require_b12x()
    num_q_heads, num_kv_heads, head_dim, page_size = 16, 2, 128, 128
    q_len, kv_len = 16, 2048
    (
        q,
        k_cache,
        k_scales,
        v_cache,
        v_scales,
        page_table,
        cache_seqlens,
        cu_seqlens_q,
    ) = _build_kv_inputs(
        kv_format="nvfp4_4o6k",
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        page_size=page_size,
        q_len=q_len,
        kv_len=kv_len,
        device=device,
        seed=1234,
    )
    k_deq = _dequant_nvfp4_block16(k_cache, k_scales)
    v_deq = _dequant_nvfp4_block16(v_cache, v_scales)
    ref = _reference_attention(q, k_deq, v_deq, page_table, cache_seqlens, cu_seqlens_q)
    ref_norm = ref.float().norm().clamp_min(1e-6)

    caps = paged_nvfp4.Caps(
        device=device,
        kv_format="nvfp4_4o6k",
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim_qk=head_dim,
        head_dim_vo=head_dim,
        page_size=page_size,
        max_batch=1,
        max_q_per_req=q_len,
    )
    with autotune_effort("default"):
        decl = paged_nvfp4.plan(caps)
    q_seed = q.clone()
    out = torch.empty_like(q)

    def _make_call(state):
        scratch = [
            torch.empty(s.nbytes, dtype=torch.uint8, device=device)
            for s in state.scratch_specs()
        ]
        binding = state.bind(
            plan=decl,
            q=q,
            k_cache=k_cache,
            k_scales=k_scales,
            v_cache=v_cache,
            v_scales=v_scales,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
            output=out,
            scratch=scratch,
        )
        return PreparedCall(
            run=lambda: state.run(binding),
            produce=lambda: q.copy_(q_seed),
            output=out,
        )

    session = PreparationSession(
        device=device, autotune=True, compile_workers=1, cache_dir=tmp_path
    )
    prep = None
    graph = torch.cuda.CUDAGraph()
    try:
        prep = session.prepare(
            (
                decl.request(
                    name="prefill",
                    prepare_call=_make_call,
                    benchmark_call=_make_call,
                ),
            )
        )
        sel = prep.selections["prefill"]
        assert sel.source == "tuned"
        assert prep.plans["prefill"].prepared.owners == ()
        if sel.config.split_kv:
            assert (
                sel.config.min_tiles_per_split
                in _tuning._DEFAULT_EFFORT_MIN_TILES_PER_SPLIT
            )
        else:
            assert sel.config.min_tiles_per_split == 0

        scratch = _alloc_scratch(prep.plans["prefill"], device)
        binding = paged_nvfp4.bind(
            prep.plans["prefill"],
            q=q,
            k_cache=k_cache,
            k_scales=k_scales,
            v_cache=v_cache,
            v_scales=v_scales,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
            output=out,
            scratch=scratch,
        )
        out.zero_()
        paged_nvfp4.run(binding)
        torch.cuda.synchronize(device)
        eager_out = out.clone()
        assert torch.isfinite(eager_out).all()
        rel_l2 = ((eager_out.float() - ref.float()).norm() / ref_norm).item()
        assert rel_l2 < 4e-2, f"autotuned rel_l2={rel_l2:.5f} exceeded tolerance"

        with session.capture(), torch.cuda.graph(graph):
            paged_nvfp4.run(binding)
        out.fill_(float("nan"))
        for buf in scratch:
            buf.fill_(0x7F)
        graph.replay()
        torch.cuda.synchronize(device)
        assert torch.equal(out, eager_out)
    finally:
        graph.reset()
        if prep is not None:
            prep.close()
        session.close()
