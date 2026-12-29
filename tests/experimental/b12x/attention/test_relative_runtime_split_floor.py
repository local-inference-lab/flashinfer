"""Tests for runtime-bound split-KV floor knobs in relative_decode and relative_prefill."""

from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path

import pytest
import torch

from b12x.attention._shared._relative_prep import compile_key
from b12x.attention.relative_decode import _preparation as rd_prep
from b12x.attention.relative_decode import _tuning as rd_tuning
from b12x.attention.relative_prefill import _preparation as rp_prep
from b12x.attention.relative_prefill import _tuning as rp_tuning
from b12x.preparation import DeviceIdentity, ParameterBinding


SM121 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
SM120 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell")


def test_relative_decode_runtime_min_tiles_deduplicates_compile_keys_and_jobs_cpu() -> (
    None
):
    """min_tiles_per_split is RUNTIME-bound, halving split-KV compiles and deduplicating CompileJobs."""
    assert rd_tuning.TUNING.candidate_contract_version == 4
    assert rd_prep._COMPILE_VERSION == 10
    by_name = {k.name: k for k in rd_tuning.TUNING.knobs}
    assert by_name["min_tiles_per_split"].binding is ParameterBinding.RUNTIME

    q = rd_tuning.RelativeDecodeQuery(
        num_q_heads=32,
        num_kv_heads=4,
        head_dim=128,
        is_window=True,
        commit_ring=True,
        page_or_window=1024,
        window_left=1023,
        rel_extent=1024,
        max_batch=2,
        max_q_per_req=1,
        max_total_q=2,
        sm_count=48,
        autotune_effort="audit",
    )
    space = rd_tuning.TUNING.parameter_space(q, SM121)
    split_cfgs = [cfg for _, cfg in rd_tuning.TUNING.choices(q, SM121) if cfg.split_kv]
    assert {cfg.min_tiles_per_split for cfg in split_cfgs} == {1, 2}

    # For a fixed compile-bound tuple, varying max_splits and min_tiles_per_split
    # maps to ONE compile_key and ONE normalized CompileJob payload.
    fixed_split = [
        cfg for cfg in split_cfgs if cfg.num_consumer_warps == 2 and cfg.num_stages == 6
    ]
    assert len(fixed_split) >= 4
    assert len({compile_key(rd_tuning.TUNING, q, cfg) for cfg in fixed_split}) == 1
    assert (
        len(
            {
                tuple(sorted(rd_prep._compile_config_payload(cfg).items()))
                for cfg in fixed_split
            }
        )
        == 1
    )

    # Audit split-KV compile keys are halved compared to compile-binding min_tiles_per_split.
    split_ckeys = {compile_key(rd_tuning.TUNING, q, cfg) for cfg in split_cfgs}
    compile_assigns = {
        space.compile_assignment(assign)
        for assign, cfg in rd_tuning.TUNING.choices(q, SM121)
        if cfg.split_kv
    }
    assert len(split_ckeys) == len(compile_assigns) == 184


def test_relative_prefill_runtime_min_stages_races_default_with_zero_extra_compiles_cpu() -> (
    None
):
    """min_stages_per_split is RUNTIME-bound, halves audit compiles, and races (4, 16) in default."""
    assert rp_tuning.TUNING.candidate_contract_version == 4
    assert rp_prep._COMPILE_VERSION == 10
    by_name = {k.name: k for k in rp_tuning.TUNING.knobs}
    assert by_name["min_stages_per_split"].binding is ParameterBinding.RUNTIME

    for dev, sm in ((SM121, 48), (SM120, 188)):
        q_def = rp_tuning.RelativePrefillQuery(
            num_q_heads=24,
            num_kv_heads=8,
            head_dim=128,
            page_size=128,
            rel_extent=1024,
            max_batch=1,
            max_total_q=256,
            sm_count=sm,
            window_left=-1,
            autotune_effort="default",
        )
        default_cfg = rp_tuning.TUNING.default_config(q_def, dev)
        def_cfgs = [cfg for _, cfg in rp_tuning.TUNING.choices(q_def, dev)]
        assert default_cfg in def_cfgs

        # Both min_stages_per_split=4 and 16 are raced on the split-KV ladder at default effort.
        split_def = [cfg for cfg in def_cfgs if cfg.split_kv]
        assert {cfg.min_stages_per_split for cfg in split_def} == {4, 16}

        # Varying min_stages_per_split adds 0 extra compile keys and 0 extra CompileJob payloads.
        ckeys_with_both = {
            compile_key(rp_tuning.TUNING, q_def, cfg) for cfg in def_cfgs
        }
        ckeys_only_default_floor = {
            compile_key(rp_tuning.TUNING, q_def, cfg)
            for cfg in def_cfgs
            if (not cfg.split_kv) or cfg.min_stages_per_split == 4
        }
        assert ckeys_with_both == ckeys_only_default_floor

        payloads_split = {
            tuple(sorted(rp_prep._compile_config_payload(cfg).items()))
            for cfg in split_def
            if (cfg.q_tile_tokens, cfg.grouped, cfg.num_stages, cfg.q_in_smem)
            == (
                split_def[0].q_tile_tokens,
                split_def[0].grouped,
                split_def[0].num_stages,
                split_def[0].q_in_smem,
            )
        }
        assert len(payloads_split) == 1

        # Effort "off" remains pinned to the single default_config.
        off_cfgs = [
            cfg
            for _, cfg in rp_tuning.TUNING.choices(
                replace(q_def, autotune_effort="off"), dev
            )
        ]
        assert off_cfgs == [default_cfg]

    # Audit split-KV compile keys are halved compared to compile-binding min_stages_per_split.
    q_aud = rp_tuning.RelativePrefillQuery(
        num_q_heads=24,
        num_kv_heads=8,
        head_dim=128,
        page_size=128,
        rel_extent=1024,
        max_batch=1,
        max_total_q=256,
        sm_count=48,
        window_left=-1,
        autotune_effort="audit",
    )
    aud_split = [
        cfg for _, cfg in rp_tuning.TUNING.choices(q_aud, SM121) if cfg.split_kv
    ]
    assert len({compile_key(rp_tuning.TUNING, q_aud, cfg) for cfg in aud_split}) == 35


def test_relative_decode_runtime_min_tiles_zero_extra_cubins_and_parity_gpu(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Changing min_tiles_per_split compiles 0 extra .o files and matches FP32 reference on GPU."""
    from b12x._lib.compiler import clear_compile_cache
    from b12x.attention import relative_decode
    from b12x.preparation import PreparationSession, PreparedCall
    from b12x.testing.reference.helpers import require_b12x

    from .test_relative_decode_sm121_tuning import _reference_window_relative_decode

    device = require_b12x()
    if not relative_decode.is_supported(device):
        pytest.skip("relative_decode unsupported on this device")

    cache_dir = tmp_path / "compile_cache_rd"
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(cache_dir))
    clear_compile_cache()
    rd_prep.compile_relative_decode.cache_clear()

    try:
        torch.manual_seed(4201)
        hq, hkv, d = 32, 4, 128
        window = 1024
        rel_extent = 1024
        scale = 1.0 / math.sqrt(float(d))
        q = torch.randn((1, hq, d), dtype=torch.bfloat16, device=device) * 0.25
        new_k = torch.randn((1, hkv, d), dtype=torch.bfloat16, device=device) * 0.25
        new_v = torch.randn((1, hkv, d), dtype=torch.bfloat16, device=device) * 0.25
        k_cache_init = (torch.randn((1, window, hkv, d), device=device) * 0.25).to(
            torch.float8_e4m3fn
        )
        v_cache_init = (torch.randn((1, window, hkv, d), device=device) * 0.25).to(
            torch.float8_e4m3fn
        )
        state_rows = torch.tensor([0], dtype=torch.int64, device=device)
        starts = torch.tensor([window - 1], dtype=torch.int64, device=device)
        cu_q = torch.tensor([0, 1], dtype=torch.int32, device=device)
        bias = (
            torch.randn((1, hq, rel_extent), dtype=torch.bfloat16, device=device) * 0.1
        )
        gate = torch.randn((1, hq, d), dtype=torch.bfloat16, device=device) * 0.5
        sink = torch.randn((1, hq), dtype=torch.bfloat16, device=device) * 0.25

        caps = relative_decode.Caps(
            num_q_heads=hq,
            num_kv_heads=hkv,
            head_dim=d,
            is_window=True,
            commit_ring=True,
            page_or_window=window,
            window_left=window - 1,
            rel_extent=rel_extent,
            max_batch=1,
            max_q_per_req=1,
            max_total_q=1,
            device=device,
        )
        ref = _reference_window_relative_decode(
            q,
            new_k,
            new_v,
            k_cache_init,
            v_cache_init,
            state_rows,
            starts,
            cu_q,
            bias,
            gate,
            sink,
            window_left=window - 1,
            softmax_scale=scale,
        )

        obj_counts: list[int] = []
        for min_tiles in (1, 2, 8):
            k_cache = k_cache_init.clone()
            v_cache = v_cache_init.clone()
            out = torch.full(
                (1, hq, d), float("nan"), dtype=torch.bfloat16, device=device
            )
            cfg = rd_tuning.RelativeDecodeConfig(
                split_kv=True,
                max_splits=8,
                stage_rows=16,
                num_stages=6,
                num_consumer_warps=2,
                min_tiles_per_split=min_tiles,
            )
            with PreparationSession(device=device, autotune=False) as session:
                plan = relative_decode.plan(caps, override=cfg)
                session.prepare(
                    (
                        plan.request(
                            name=f"rd_min_tiles_{min_tiles}",
                            prepare_call=lambda _st: PreparedCall(run=lambda: None),
                        ),
                    )
                )
                session.freeze()
                sc = [
                    torch.empty(sp.shape, dtype=sp.dtype, device=sp.device)
                    for sp in plan.scratch_specs()
                ]
                binding = relative_decode.bind(
                    plan,
                    q=q,
                    new_k=new_k,
                    new_v=new_v,
                    k_cache=k_cache,
                    v_cache=v_cache,
                    state_rows=state_rows,
                    starts=starts,
                    cu_seqlens_q=cu_q,
                    bias=bias,
                    gate=gate,
                    sink=sink,
                    gated=out,
                    scratch=sc,
                    softmax_scale=scale,
                )
                out.fill_(float("nan"))
                relative_decode.run(binding)
                torch.cuda.synchronize(device)
                assert torch.isfinite(out).all()
                torch.testing.assert_close(
                    out.float(), ref.float(), atol=2.5e-2, rtol=2.5e-2
                )

                graph = torch.cuda.CUDAGraph()
                try:
                    with torch.cuda.graph(graph):
                        relative_decode.run(binding)
                    k_cache.copy_(k_cache_init)
                    v_cache.copy_(v_cache_init)
                    out.fill_(float("nan"))
                    graph.replay()
                    torch.cuda.synchronize(device)
                    assert torch.isfinite(out).all()
                    torch.testing.assert_close(
                        out.float(), ref.float(), atol=2.5e-2, rtol=2.5e-2
                    )
                finally:
                    graph.reset()
                obj_counts.append(len(list(cache_dir.rglob("*.o"))))

        assert obj_counts[0] > 0
        assert obj_counts[0] == obj_counts[1] == obj_counts[2]
    finally:
        rd_prep.compile_relative_decode.cache_clear()
        clear_compile_cache()


def test_relative_prefill_runtime_min_stages_zero_extra_cubins_and_parity_gpu(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Changing min_stages_per_split compiles 0 extra .o files and matches FP32 reference on GPU."""
    from b12x._lib.compiler import clear_compile_cache
    from b12x.attention import relative_prefill
    from b12x.preparation import PreparationSession, PreparedCall
    from b12x.testing.reference.helpers import require_b12x

    from .test_sm121_relative_prefill_defaults import _reference_relative_prefill_fp32

    device = require_b12x()
    if not relative_prefill.is_supported(device):
        pytest.skip("relative_prefill unsupported on this device")

    cache_dir = tmp_path / "compile_cache_rp"
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(cache_dir))
    clear_compile_cache()
    rp_prep.compile_relative_prefill.cache_clear()

    try:
        torch.manual_seed(4202)
        hq, hkv, d = 24, 8, 128
        page_size = 128
        rel_extent = 1024
        q_len, kv_len = 256, 2048
        num_pages = kv_len // page_size
        q = torch.randn((q_len, hq, d), dtype=torch.bfloat16, device=device) * 0.25
        k_cache = (
            torch.randn((num_pages, page_size, hkv, d), device=device) * 0.25
        ).to(torch.float8_e4m3fn)
        v_cache = (
            torch.randn((num_pages, page_size, hkv, d), device=device) * 0.25
        ).to(torch.float8_e4m3fn)
        page_table = torch.arange(num_pages, dtype=torch.int32, device=device).view(
            1, -1
        )
        lengths = torch.tensor([kv_len], dtype=torch.int32, device=device)
        cu_q = torch.tensor([0, q_len], dtype=torch.int32, device=device)
        bias = (
            torch.randn((q_len, hq, rel_extent), dtype=torch.bfloat16, device=device)
            * 0.1
        )
        gate = torch.randn((q_len, hq, d), dtype=torch.bfloat16, device=device) * 0.5
        sink = torch.randn((q_len, hq), dtype=torch.bfloat16, device=device) * 0.25

        caps = relative_prefill.Caps(
            num_q_heads=hq,
            num_kv_heads=hkv,
            head_dim=d,
            page_size=page_size,
            rel_extent=rel_extent,
            max_batch=1,
            max_total_q=q_len,
            window_left=-1,
            device=device,
        )
        ref = _reference_relative_prefill_fp32(
            q,
            k_cache,
            v_cache,
            page_table,
            lengths,
            cu_q,
            bias,
            gate,
            sink,
            window_left=-1,
        )

        obj_counts: list[int] = []
        for min_stages in (4, 16):
            out = torch.full(
                (q_len, hq, d), float("nan"), dtype=torch.bfloat16, device=device
            )
            cfg = rp_tuning.RelativePrefillConfig(
                q_tile_tokens=64,
                grouped=True,
                stage_rows=64,
                bn_sub=64,
                num_stages=3,
                split_kv=True,
                max_splits=4,
                min_stages_per_split=min_stages,
                q_in_smem=False,
            )
            with PreparationSession(device=device, autotune=False) as session:
                plan = relative_prefill.plan(caps, override=cfg)
                session.prepare(
                    (
                        plan.request(
                            name=f"rp_min_stages_{min_stages}",
                            prepare_call=lambda _st: PreparedCall(run=lambda: None),
                        ),
                    )
                )
                session.freeze()
                sc = tuple(
                    torch.empty(sp.shape, dtype=sp.dtype, device=sp.device)
                    for sp in rp_prep.scratch_specs(
                        plan.prepared.state.query,
                        plan.prepared.state.config,
                        device,
                    )
                )
                binding = plan.prepared.state.bind(
                    plan=plan,
                    scratch=sc,
                    q=q,
                    k_cache=k_cache,
                    v_cache=v_cache,
                    page_table=page_table,
                    lengths=lengths,
                    cu_seqlens_q=cu_q,
                    bias=bias,
                    gate=gate,
                    sink=sink,
                    gated=out,
                )

                out.fill_(float("nan"))
                relative_prefill.run(binding)
                torch.cuda.synchronize(device)
                assert torch.isfinite(out).all()
                torch.testing.assert_close(
                    out.float(), ref.float(), atol=2.5e-2, rtol=2.5e-2
                )

                graph = torch.cuda.CUDAGraph()
                try:
                    with torch.cuda.graph(graph):
                        relative_prefill.run(binding)
                    out.fill_(float("nan"))
                    graph.replay()
                    torch.cuda.synchronize(device)
                    assert torch.isfinite(out).all()
                    torch.testing.assert_close(
                        out.float(), ref.float(), atol=2.5e-2, rtol=2.5e-2
                    )
                finally:
                    graph.reset()
                obj_counts.append(len(list(cache_dir.rglob("*.o"))))

        assert obj_counts[0] > 0
        assert obj_counts[0] == obj_counts[1]
    finally:
        rp_prep.compile_relative_prefill.cache_clear()
        clear_compile_cache()
