# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit and SM120/SM121 CUDA tests for paged_nvfp4 split_wave_factor tuning."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from b12x.attention import paged_kv_write, paged_nvfp4
from b12x.attention.paged_nvfp4 import _preparation, _tuning
from b12x.preparation import (
    DeviceIdentity,
    FrozenMapping,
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

SM121_48 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10 48SM")
SM121_44 = DeviceIdentity("nvidia", (12, 1), 44, "NVIDIA GB10 44SM")
SM121_40 = DeviceIdentity("nvidia", (12, 1), 40, "NVIDIA GB10 40SM")
SM121_GREEN_24 = DeviceIdentity("nvidia", (12, 1), 24, "NVIDIA GB10 GreenCtx 24SM")
SM121_TINY_4 = DeviceIdentity("nvidia", (12, 1), 4, "Synthetic SM121 4SM")
SM120_188 = DeviceIdentity("nvidia", (12, 0), 188, "Synthetic SM120 188SM")
SM120_170 = DeviceIdentity("nvidia", (12, 0), 170, "NVIDIA RTX 5090")
SM120_128 = DeviceIdentity("nvidia", (12, 0), 128, "Synthetic SM120 128SM")
SM120_84 = DeviceIdentity("nvidia", (12, 0), 84, "NVIDIA RTX 5080")
SM120_70 = DeviceIdentity("nvidia", (12, 0), 70, "NVIDIA RTX 5070 Ti")
SM120_36 = DeviceIdentity("nvidia", (12, 0), 36, "NVIDIA RTX 5060 Ti")
SM120_GREEN_24 = DeviceIdentity("nvidia", (12, 0), 24, "Synthetic SM120 GreenCtx 24SM")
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


@pytest.mark.parametrize(
    "device",
    [
        SM121_48,
        SM121_44,
        SM121_40,
        SM121_GREEN_24,
        SM120_36,
        SM120_70,
        SM120_84,
        SM120_128,
        SM120_170,
        SM120_188,
        SM120_GREEN_24,
    ],
)
def test_sm12x_split_wave_factor_search_space_and_compile_dedup(device):
    q = _query(max_q_per_req=16)
    default_cfg = _tuning.default_config(q, device)
    assert default_cfg.split_kv is True
    assert default_cfg.work_slots == device.sm_count
    assert default_cfg.num_stages == (3 if device.compute_capability == (12, 1) else 4)

    off_cfgs = [
        c for _, c in _tuning.TUNING.choices(replace(q, autotune_effort="off"), device)
    ]
    def_cfgs = [
        c
        for _, c in _tuning.TUNING.choices(
            replace(q, autotune_effort="default"), device
        )
    ]
    aud_cfgs = [
        c
        for _, c in _tuning.TUNING.choices(replace(q, autotune_effort="audit"), device)
    ]

    assert off_cfgs == [default_cfg]
    assert set(off_cfgs) <= set(def_cfgs) <= set(aud_cfgs)

    # default races non-split + (wf in {1, 2} x min_tiles in {2, 4, 8, 16}) across all 3 stages (27 total);
    # audit adds wf in {3, 4} and min_tiles=1 (63 total).
    assert len(def_cfgs) == 3 + 3 * 2 * len(_tuning._DEFAULT_EFFORT_MIN_TILES_PER_SPLIT)
    assert len(aud_cfgs) == 3 + 3 * 4 * len(_tuning.MIN_TILES_PER_SPLIT_CHOICES)
    assert sorted({c.work_slots for c in def_cfgs if c.split_kv}) == [
        device.sm_count // 2,
        device.sm_count,
    ]
    assert sorted({c.work_slots for c in aud_cfgs if c.split_kv}) == [
        device.sm_count // 2,
        device.sm_count,
        (device.sm_count * 3) // 2,
        device.sm_count * 2,
    ]

    # Wrapped DetectedDevice-like objects must resolve identically to DeviceIdentity.
    wrapped = SimpleNamespace(ordinal=0, identity=device)
    assert _tuning.default_config(q, wrapped) == default_cfg
    assert [
        c
        for _, c in _tuning.TUNING.choices(
            replace(q, autotune_effort="default"), wrapped
        )
    ] == def_cfgs

    # All (split_wave_factor, min_tiles_per_split) variants for the same num_stages
    # share one compile key and one CompileJob (zero extra cubin compilations).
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
    detected = SimpleNamespace(ordinal=0, identity=device)
    split_s4 = [c for c in aud_cfgs if c.split_kv and c.num_stages == 4]
    assert len(split_s4) == 4 * len(_tuning.MIN_TILES_PER_SPLIT_CHOICES)
    compile_keys = {_preparation._compile_key(q, c) for c in split_s4}
    compile_jobs = [plan._compile_jobs(c, detected) for c in split_s4]
    assert len(compile_keys) == 1
    assert all(job == compile_jobs[0] for job in compile_jobs)
    for cfg in split_s4:
        _tuning.validate_config(q, cfg, device)
        specs = _preparation.scratch_specs(q, cfg, torch.device("cpu"))
        assert [s.name for s in specs] == [
            "paged_nvfp4.split_o",
            "paged_nvfp4.split_lse",
        ]
        assert specs[0].shape == (
            cfg.partial_rows_capacity,
            q.num_q_heads,
            q.head_dim_vo,
        )
        assert specs[1].shape == (cfg.partial_rows_capacity, q.num_q_heads)


@pytest.mark.parametrize("device", [SM103_148, None])
def test_non_sm12x_and_none_keep_wf2_only_across_efforts(device):
    q = _query(max_q_per_req=16)
    for effort in ("off", "default", "audit"):
        active = replace(q, autotune_effort=effort)
        cfgs = [c for _, c in _tuning.TUNING.choices(active, device)]
        split_cfgs = [c for c in cfgs if c.split_kv]
        if device is None:
            assert split_cfgs == []
        else:
            assert {c.work_slots for c in split_cfgs} == {device.sm_count}

    if device is not None:
        with pytest.raises(ValueError, match="SM120/SM121"):
            _tuning._materialize(
                q,
                device,
                FrozenMapping(
                    {"num_stages": 4, "split_kv": True, "split_wave_factor": 1}
                ),
            )


def test_sm121_dedup_and_partial_eligibility_preserve_default():
    # At max_q=512 (32 q-tiles, grid_y=2) on 48 SMs: wf=1 yields 24 <= 32 (ineligible),
    # while wf=2 (48), wf=3 (72), wf=4 (96) remain eligible.
    q_mid = _query(max_q_per_req=512)
    assert _tuning._eligible_split_wave_factors(q_mid, SM121_48) == (2, 3, 4)
    def_cfgs = [
        c
        for _, c in _tuning.TUNING.choices(
            replace(q_mid, autotune_effort="default"), SM121_48
        )
    ]
    aud_cfgs = [
        c
        for _, c in _tuning.TUNING.choices(
            replace(q_mid, autotune_effort="audit"), SM121_48
        )
    ]
    assert len(def_cfgs) == 3 + 3 * len(_tuning._DEFAULT_EFFORT_MIN_TILES_PER_SPLIT)
    assert len(aud_cfgs) == 3 + 3 * 3 * len(_tuning.MIN_TILES_PER_SPLIT_CHOICES)
    assert _tuning.default_config(q_mid, SM121_48) in def_cfgs

    # SM120 partial eligibility on 36-SM RTX 5060 Ti at max_q=384 (24 q-tiles, grid_y=2):
    # wf=1 yields 18 <= 24 (ineligible), while wf=2 (36), wf=3 (54), wf=4 (72) remain eligible.
    q_sm120_mid = _query(max_q_per_req=384)
    assert _tuning._eligible_split_wave_factors(q_sm120_mid, SM120_36) == (2, 3, 4)
    sm120_def_cfgs = [
        c
        for _, c in _tuning.TUNING.choices(
            replace(q_sm120_mid, autotune_effort="default"), SM120_36
        )
    ]
    assert len(sm120_def_cfgs) == 3 + 3 * len(
        _tuning._DEFAULT_EFFORT_MIN_TILES_PER_SPLIT
    )
    assert _tuning.default_config(q_sm120_mid, SM120_36) in sm120_def_cfgs

    # Tiny SM count (4 SMs, grid_y=4): wf=1 -> 1 (<=1 tile, ineligible), wf=2 -> 2 (eligible).
    q_d256 = _query(
        kv_format="nvfp4_4o6kv",
        num_q_heads=16,
        num_kv_heads=2,
        head_dim_qk=256,
        head_dim_vo=256,
        max_q_per_req=16,
    )
    assert _tuning._eligible_split_wave_factors(q_d256, SM121_TINY_4) == (2, 3, 4)
    assert _tuning.default_config(q_d256, SM121_TINY_4) in [
        c
        for _, c in _tuning.TUNING.choices(
            replace(q_d256, autotune_effort="default"), SM121_TINY_4
        )
    ]


def test_split_wave_factor_validation_rejections():
    q = _query(max_q_per_req=16)
    with pytest.raises(ValueError, match="must be None when split_kv=False"):
        _tuning._materialize(
            q,
            SM121_48,
            FrozenMapping({"num_stages": 3, "split_kv": False, "split_wave_factor": 1}),
        )
    with pytest.raises(ValueError, match="requires an integer split_wave_factor"):
        _tuning._materialize(
            q,
            SM121_48,
            FrozenMapping(
                {"num_stages": 3, "split_kv": True, "split_wave_factor": None}
            ),
        )
    with pytest.raises(ValueError, match="split_wave_factor must be one of"):
        _tuning._materialize(
            q,
            SM121_48,
            FrozenMapping({"num_stages": 3, "split_kv": True, "split_wave_factor": 5}),
        )
    with pytest.raises(TypeError, match="wave_factor must be an int"):
        _tuning.resolve_split_kv_config(q, 48, wave_factor=True)
    with pytest.raises(ValueError, match="wave_factor must be positive"):
        _tuning.resolve_split_kv_config(q, 48, wave_factor=0)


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
    ("kv_format", "head_dim"),
    [("nvfp4_4o6k", 128), ("nvfp4_4o6kv", 256)],
)
def test_sm12x_split_wave_factor_cuda_graph_fp32_parity(kv_format, head_dim):
    device = require_b12x()
    if torch.cuda.get_device_capability(device) not in ((12, 0), (12, 1)):
        pytest.skip("SM120/SM121-only split_wave_factor test")

    num_q_heads, num_kv_heads = 16, 2
    page_size, q_len, kv_len = 128, 16, 4096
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
        seed=20261228 + head_dim,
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
    with (
        autotune_effort("audit"),
        PreparationSession(device=device, autotune=False, compile_workers=0) as sess,
    ):
        base_plan = paged_nvfp4.plan(caps)
        plans = {
            wf: paged_nvfp4.plan(
                caps,
                override=_tuning.TUNING.lower(
                    base_plan.query,
                    sess.device.identity,
                    FrozenMapping(
                        {
                            "num_stages": 3,
                            "split_kv": True,
                            "split_wave_factor": wf,
                            "min_tiles_per_split": _tuning.default_min_tiles_per_split(
                                page_size,
                                _tuning.default_stage_rows(head_dim, head_dim),
                            ),
                        }
                    ),
                ),
            )
            for wf in _tuning.SPLIT_WAVE_FACTORS
        }
        sess.prepare(
            tuple(
                plan.request(
                    name=f"wf_{wf}",
                    prepare_call=lambda _s: PreparedCall(run=lambda: None),
                )
                for wf, plan in plans.items()
            )
        )
        sess.freeze()

        for wf, plan in plans.items():
            scratch = _alloc_scratch(plan, device)
            out = torch.full_like(q, float("nan"))
            binding = paged_nvfp4.bind(
                plan,
                q=q,
                k_cache=k_cache,
                k_scales=k_scales,
                v_cache=v_cache,
                v_scales=v_scales,
                output=out,
                page_table=page_table,
                cache_seqlens=cache_seqlens,
                cu_seqlens_q=cu_seqlens_q,
                scratch=scratch,
            )
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                paged_nvfp4.run(binding)
            out.fill_(float("nan"))
            for buf in scratch:
                buf.fill_(0x7F)
            graph.replay()
            torch.cuda.synchronize(device)
            graph.reset()
            assert torch.isfinite(out).all(), f"wf={wf} produced non-finite values"
            rel_l2 = ((out.float() - ref.float()).norm() / ref_norm).item()
            assert rel_l2 < 4e-2, f"wf={wf} rel_l2={rel_l2:.5f} exceeded tolerance"


@torch.no_grad()
def test_sm12x_preparation_session_autotune_races_split_wave_factor(tmp_path):
    device = require_b12x()
    if torch.cuda.get_device_capability(device) not in ((12, 0), (12, 1)):
        pytest.skip("SM120/SM121-only split_wave_factor autotune test")

    num_q_heads, num_kv_heads = 16, 2
    head_dim, page_size, q_len, kv_len = 128, 128, 16, 8192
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
        seed=20261229,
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
        tuned_plan = paged_nvfp4.plan(caps)

    seen_work_slots: set[int] = set()

    def _bench_call(state):
        seen_work_slots.add(state.config.work_slots)
        sc = [
            torch.empty(sp.nbytes, dtype=torch.uint8, device=sp.device)
            for sp in state.scratch_specs()
        ]
        out_tmp = torch.empty_like(q)
        binding = state.bind(
            plan=tuned_plan,
            q=q,
            k_cache=k_cache,
            k_scales=k_scales,
            v_cache=v_cache,
            v_scales=v_scales,
            output=out_tmp,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
            scratch=sc,
        )
        return PreparedCall(
            run=lambda b=binding: state.run(b),
            output=out_tmp,
            produce=lambda o=out_tmp: o.zero_(),
            owners=(out_tmp, *sc),
        )

    with PreparationSession(
        device=device,
        autotune=True,
        compile_workers=0,
        cache_dir=tmp_path / "race_cache",
    ) as sess:
        sess.prepare(
            (
                tuned_plan.request(
                    name="sm12x_wf_race",
                    prepare_call=lambda _s: PreparedCall(run=lambda: None),
                    benchmark_call=_bench_call,
                ),
            )
        )
        sess.freeze()
        sm_count = sess.device.identity.sm_count
        assert {0, sm_count // 2, sm_count} <= seen_work_slots
        assert tuned_plan.selection is not None
        scratch = _alloc_scratch(tuned_plan, device)
        out = torch.full_like(q, float("nan"))
        binding = paged_nvfp4.bind(
            tuned_plan,
            q=q,
            k_cache=k_cache,
            k_scales=k_scales,
            v_cache=v_cache,
            v_scales=v_scales,
            output=out,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
            scratch=scratch,
        )
        paged_nvfp4.run(binding)
        torch.cuda.synchronize(device)
        assert torch.isfinite(out).all()
        rel_l2 = ((out.float() - ref.float()).norm() / ref_norm).item()
        assert rel_l2 < 4e-2, f"tuned rel_l2={rel_l2:.5f} exceeded tolerance"
