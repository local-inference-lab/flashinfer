# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU CompileJob dedup and SM12x CUDA parity tests for pcie DMA, ep_moe, and strided sparse_mla."""

from __future__ import annotations

from dataclasses import replace
import os
from types import SimpleNamespace

import pytest
import torch

from b12x.attention.dense_mla.planner import Budget
from b12x.attention.sparse_mla import strided as sparse_mla_strided
from b12x.comm.pcie import _dma_preparation as dma_prep
from b12x.comm.pcie._tuning import PcieQuery, TUNING as PCIE_TUNING
from b12x.moe import ep_moe as public_ep_moe
from b12x.moe.ep_moe import _impl as ep_impl
from b12x.moe.ep_moe import _preparation as ep_prep
from b12x.moe.ep_moe._tuning import (
    EpMoeConfig,
    EpMoeQuery,
    TUNING as EP_TUNING,
    _resolve_block_size_m,
)
from b12x.moe.fused_moe._impl import plan_b12x_fp4_moe_weights
from b12x.preparation import (
    DeviceIdentity,
    FrozenMapping,
    PreparationSession,
    PreparedCall,
)


def _cuda_enabled() -> bool:
    return (
        os.environ.get("FLARE_RUN_CUDA_TESTS") == "1"
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability()[0] >= 12
    )


def _sm121_device() -> SimpleNamespace:
    return SimpleNamespace(
        ordinal=0,
        identity=DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10"),
    )


def _fake_dma_runtime(
    *,
    world_size: int = 4,
    rank: int = 0,
    wire_mode: str = "",
    max_bytes: int = 1 << 20,
    shard_capacity: int = 1 << 18,
    pieces_override: int = 0,
    a2a_chunks_override: int = 0,
    stage_numel: int = 0,
    device: str = "cuda:0",
) -> SimpleNamespace:
    installed: list[object] = []
    stage = None if stage_numel == 0 else SimpleNamespace(numel=lambda: stage_numel)
    return SimpleNamespace(
        world_size=world_size,
        rank=rank,
        max_bytes=max_bytes,
        shard_capacity=shard_capacity,
        _fp8=wire_mode,
        _pieces_override=pieces_override,
        _a2a_chunks_override=a2a_chunks_override,
        _flag_slots=272,
        _slab_nbytes=shard_capacity * 8,
        _local_accum=SimpleNamespace(nbytes=shard_capacity),
        _fp8_stage=stage,
        _fp8_stage_stride=stage_numel,
        device=torch.device(device),
        _installed=installed,
        _kernels=SimpleNamespace(install=lambda launchers: installed.append(launchers)),
    )


def _ep_weight_plan(*, local_experts: int = 4):
    return plan_b12x_fp4_moe_weights(
        quant_modes="w4a16",
        source_format="modelopt_nvfp4",
        activation="silu",
        params_dtype=torch.bfloat16,
        num_experts=local_experts,
        hidden_size=128,
        intermediate_size=128,
        w13_layout="w13",
    )


def test_pcie_dma_compile_jobs_dedup_across_ranks_shapes_and_buffer_sizes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dev = _sm121_device()

    # 1. Distinct rank, activation shape/dtype, max_bytes, crossover overrides, and slab sizes collapse to 1 CompileJob.
    jobs = []
    for rank, shape, dtype, max_bytes, shard_cap, pieces, chunks in (
        (0, (16, 4096), torch.bfloat16, 1 << 20, 1 << 18, 0, 0),
        (1, (64, 4096), torch.float16, 2 << 20, 1 << 19, 4, 2),
        (2, (32, 2048), torch.float32, 4 << 20, 1 << 20, 8, 4),
        (3, (8, 8192), torch.bfloat16, 8 << 20, 2 << 20, 2, 1),
    ):
        rt = _fake_dma_runtime(
            world_size=4,
            rank=rank,
            wire_mode="",
            max_bytes=max_bytes,
            shard_capacity=shard_cap,
            pieces_override=pieces,
            a2a_chunks_override=chunks,
            device=f"cuda:{rank}",
        )
        q = dma_prep.query_from_metadata(rt, shape=shape, dtype=dtype)
        jobs.append(dma_prep.plan(q, runtime=rt)._compile_jobs(None, dev))

    assert len(set(jobs)) == 1
    (payload, _) = jobs[0][0].args
    assert isinstance(payload, FrozenMapping)
    canon = PcieQuery(**dict(payload))
    PCIE_TUNING.validate_query(canon, None)
    assert canon.rank == 0
    assert canon.world_size == 4
    assert dict(canon.setup) == {}
    assert dict(canon.call) == {
        "wire_mode": "",
        "add3_load_cs": dma_prep.DEFAULT_ADD3_LOAD_CS,
        "add3_store_cs": dma_prep.DEFAULT_ADD3_STORE_CS,
    }

    # 2. Genuine compile-specializing coordinates stay distinct.
    base_job = jobs[0]
    rt_w8 = _fake_dma_runtime(world_size=8, rank=0, wire_mode="")
    q_w8 = dma_prep.query_from_metadata(rt_w8, shape=(16, 4096), dtype=torch.bfloat16)
    assert dma_prep.plan(q_w8, runtime=rt_w8)._compile_jobs(None, dev) != base_job

    rt_fp8 = _fake_dma_runtime(world_size=4, rank=0, wire_mode="fp8", stage_numel=65536)
    q_fp8 = dma_prep.query_from_metadata(rt_fp8, shape=(16, 4096), dtype=torch.bfloat16)
    fp8_job = dma_prep.plan(q_fp8, runtime=rt_fp8)._compile_jobs(None, dev)
    assert fp8_job != base_job
    PCIE_TUNING.validate_query(PcieQuery(**dict(fp8_job[0].args[0])), None)

    rt_flag = _fake_dma_runtime(world_size=4, rank=0, wire_mode="")
    q_flag = dma_prep.query_from_runtime(
        rt_flag,
        surface="DmaAllReduce.all_reduce",
        call=FrozenMapping({"add3_load_cs": False}),
    )
    assert dma_prep.plan(q_flag, runtime=rt_flag)._compile_jobs(None, dev) != base_job

    q_store_flag = dma_prep.query_from_runtime(
        rt_flag,
        surface="DmaAllReduce.all_reduce",
        call=FrozenMapping({"add3_store_cs": False}),
    )
    assert (
        dma_prep.plan(q_store_flag, runtime=rt_flag)._compile_jobs(None, dev)
        != base_job
    )

    # 3. Materialize passes canonical payload while preserving exact rank/setup/call on state.
    seen: list[tuple[dict[str, object], int]] = []
    sentinel = object()
    monkeypatch.setattr(
        dma_prep,
        "compile_dma_surface",
        lambda qp, ordinal: seen.append((dict(qp), int(ordinal))) or sentinel,
    )
    from b12x._lib import compile_plan as cp_mod

    monkeypatch.setattr(cp_mod, "load_programs", lambda x: x)
    rt3 = _fake_dma_runtime(
        world_size=4, rank=3, wire_mode="", max_bytes=4 << 20, shard_capacity=1 << 19
    )
    q3 = dma_prep.query_from_metadata(rt3, shape=(32, 4096), dtype=torch.bfloat16)
    p3 = dma_prep.plan(q3, runtime=rt3)
    st3 = p3._materialize(SimpleNamespace(config=None), dev)
    assert len(seen) == 1
    assert seen[0][0]["rank"] == 0
    assert dict(seen[0][0]["setup"]) == {}
    assert st3.query is q3
    assert st3.query.rank == 3
    assert st3.query.setup["slab_nbytes"] == (1 << 19) * 8
    assert st3.launchers is sentinel


def test_ep_moe_compile_jobs_dedup_across_expert_maps_max_tokens_and_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dev = _sm121_device()
    monkeypatch.setattr(ep_impl, "get_active_sm_count", lambda _dev: 48)
    wp = _ep_weight_plan(local_experts=4)
    emap_a = ep_impl.prepare_ep_expert_map(
        torch.tensor([0, -1, 1, -1, 2, -1, 3, -1], dtype=torch.int32),
        local_num_experts=4,
        global_num_experts=8,
    )
    emap_b = ep_impl.prepare_ep_expert_map(
        torch.tensor([-1, 0, -1, 1, -1, 2, -1, 3], dtype=torch.int32),
        local_num_experts=4,
        global_num_experts=8,
    )
    assert emap_a.tensor.data_ptr() != emap_b.tensor.data_ptr()

    # 1. Distinct expert_map pointers, max_tokens, token_counts, small_m_occupancy_env,
    #    autotune_effort, and defaulted vs explicit block_size_m collapse to 1 CompileJob for num_tokens=4.
    cfg_none_bsm = EpMoeConfig(
        route_mode="packed",
        block_size_m=None,
        tile_config=None,
        pipeline_stages=None,
        small_m_occupancy=1,
        packed_schedule="fused",
    )
    jobs = []
    for emap, max_toks, extra_counts, occ_env, effort, explicit_bsm in (
        (emap_a, 4, (), None, "off", False),
        (emap_b, 16, (4,), "1", "default", False),
        (emap_b, 64, (4, 32), "2", "audit", True),
    ):
        if occ_env is None:
            monkeypatch.delenv("B12X_W4A16_SMALL_M_OCCUPANCY", raising=False)
        else:
            monkeypatch.setenv("B12X_W4A16_SMALL_M_OCCUPANCY", occ_env)
        monkeypatch.setenv("B12X_AUTOTUNE_EFFORT", effort)
        caps = ep_impl.EPMoEScratchCaps(
            max_tokens=max_toks,
            num_topk=2,
            global_num_experts=8,
            device="cpu",
            weight_plan=wp,
        )
        inv = FrozenMapping(
            {
                "expert_map_ptr": emap.tensor.data_ptr(),
                "expert_map_version": emap._version,
                "alignments": (16, 16, 16, 16, 16),
                "token_counts": extra_counts,
            }
        )
        p = ep_prep.plan(caps, expert_map=emap, invocation=inv)
        child_plan = p.variants[4] if hasattr(p, "variants") else p
        cfg = (
            replace(
                cfg_none_bsm,
                block_size_m=_resolve_block_size_m(child_plan.query, None),
            )
            if explicit_bsm
            else cfg_none_bsm
        )
        jobs.append(child_plan._compile_jobs(cfg, dev))

    assert len(set(jobs)) == 1
    qp, cp, ip, wp_payload, _ord, sm_count = jobs[0][0].args
    assert isinstance(qp, FrozenMapping)
    assert isinstance(cp, FrozenMapping)
    assert isinstance(ip, FrozenMapping)
    assert isinstance(wp_payload, FrozenMapping)
    assert dict(ip) == {}
    assert sm_count == 48
    q_canon = EpMoeQuery(**dict(qp))
    c_canon = EpMoeConfig.from_config(cp)
    EP_TUNING.validate_query(q_canon, None)
    EP_TUNING.validate_config(q_canon, c_canon, None)
    assert q_canon.max_tokens == 4
    assert q_canon.num_tokens == 4
    assert q_canon.small_m_occupancy_env is None
    assert q_canon.autotune_effort == "default"
    assert c_canon.block_size_m == _resolve_block_size_m(q_canon, None)

    # 2. Genuine compile-specializing coordinates stay distinct.
    monkeypatch.delenv("B12X_W4A16_SMALL_M_OCCUPANCY", raising=False)
    monkeypatch.setenv("B12X_AUTOTUNE_EFFORT", "default")
    base_job = jobs[0]
    caps_16 = ep_impl.EPMoEScratchCaps(
        max_tokens=16, num_topk=2, global_num_experts=8, device="cpu", weight_plan=wp
    )
    p16 = ep_prep.plan(caps_16, expert_map=emap_a)
    assert p16._compile_jobs(cfg_none_bsm, dev) != base_job
    caps_4 = ep_impl.EPMoEScratchCaps(
        max_tokens=4, num_topk=2, global_num_experts=8, device="cpu", weight_plan=wp
    )
    p4 = ep_prep.plan(caps_4, expert_map=emap_a)
    assert p4._compile_jobs(replace(cfg_none_bsm, route_mode="direct"), dev) != base_job
    assert p4._compile_jobs(replace(cfg_none_bsm, block_size_m=32), dev) != base_job
    p4_i64 = ep_prep.plan(
        caps_4,
        expert_map=emap_a,
        invocation=FrozenMapping({"route_ids_dtype": "int64"}),
    )
    assert p4_i64._compile_jobs(cfg_none_bsm, dev) != base_job
    sm170 = SimpleNamespace(
        ordinal=0, identity=DeviceIdentity("nvidia", (12, 0), 170, "RTX PRO 6000")
    )
    assert p4._compile_jobs(cfg_none_bsm, sm170) != base_job

    # 3. Materialize passes canonical query/config/empty-invocation while retaining real query & expert_map.
    seen: list[tuple[dict[str, object], dict[str, object], dict[str, object]]] = []
    fake_progs = {
        "fused": object(),
        "topk_sum": object(),
        "route_pack": object(),
        "route_id_sanitize": None,
    }
    monkeypatch.setattr(
        ep_prep,
        "compile_ep_moe",
        lambda q_p, c_p, i_p, w_p, ordinal, sms=None: seen.append(
            (dict(q_p), dict(c_p), dict(i_p))
        )
        or fake_progs,
    )
    monkeypatch.setattr(ep_prep, "load_programs", lambda _p: None)
    monkeypatch.setattr(ep_prep, "_rot_scales_dummy", lambda _d: None)
    p_comp = ep_prep.plan(
        caps_16,
        expert_map=emap_b,
        invocation=FrozenMapping(
            {
                "expert_map_ptr": emap_b.tensor.data_ptr(),
                "expert_map_version": emap_b._version,
                "token_counts": (4,),
            }
        ),
    )
    st4 = p_comp.variants[4]._materialize(SimpleNamespace(config=cfg_none_bsm), dev)
    assert len(seen) == 1
    assert seen[0][0]["max_tokens"] == 4
    assert seen[0][1]["block_size_m"] == _resolve_block_size_m(
        p_comp.variants[4].query, None
    )
    assert seen[0][2] == {}
    assert st4.query.max_tokens == 16
    assert st4.caps.max_tokens == 4
    assert st4.expert_map is emap_b


def test_strided_sparse_mla_compile_jobs_dedup_across_devices_and_pool_sizes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dev = _sm121_device()
    # Stub device properties so _materialize_layout runs cleanly on CPU-only CI.
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _d: SimpleNamespace(shared_memory_per_block_optin=101_376),
    )
    from b12x.attention.dense_mla import _scratch as dmla_scratch

    monkeypatch.setattr(dmla_scratch, "get_active_sm_count", lambda _d: 48)

    # 1. Distinct device ordinals, num_cache_blocks, max_physical_records, and use_cuda_graph collapse to 1 CompileJob.
    jobs = []
    for dev_str, blocks, max_recs, use_cg in (
        ("cuda:0", 4, 256, False),
        ("cuda:1", 16, 1024, True),
        ("cuda:7", 128, 16384, False),
        ("cuda:3", 256, 32768, True),
    ):
        caps = sparse_mla_strided.Caps(
            device=dev_str,
            num_q_heads=16,
            tp_size=8,
            max_q_rows=4,
            num_cache_blocks=blocks,
            max_physical_records=max_recs,
            use_cuda_graph=use_cg,
        )
        jobs.append(sparse_mla_strided.plan(caps)._compile_jobs(None, dev))

    assert len(set(jobs)) == 1
    (compile_caps, _) = jobs[0][0].args
    assert isinstance(compile_caps, sparse_mla_strided.Caps)
    assert compile_caps.device == torch.device("cpu")
    assert compile_caps.num_cache_blocks == 1
    assert compile_caps.max_physical_records == sparse_mla_strided.BLOCK_SIZE
    assert compile_caps.use_cuda_graph is False
    assert compile_caps.max_q_rows == 4

    # 2. Genuine compile-specializing coordinates stay distinct.
    base_job = jobs[0]
    caps_rows8 = sparse_mla_strided.Caps(
        device="cuda:0",
        num_q_heads=16,
        tp_size=8,
        max_q_rows=8,
        num_cache_blocks=4,
    )
    assert sparse_mla_strided.plan(caps_rows8)._compile_jobs(None, dev) != base_job

    caps_budget = sparse_mla_strided.Caps(
        device="cuda:0",
        num_q_heads=16,
        tp_size=8,
        max_q_rows=4,
        num_cache_blocks=4,
        budget=Budget(max_splits=2),
    )
    assert sparse_mla_strided.plan(caps_budget)._compile_jobs(None, dev) != base_job

    # 3. Materialize passes canonical compile_caps while retaining full runtime caps on layout.
    seen: list[tuple[sparse_mla_strided.Caps, int]] = []
    sentinel = {"decode": object()}
    monkeypatch.setattr(
        sparse_mla_strided,
        "compile_strided_sparse_mla",
        lambda c, ordinal: seen.append((c, int(ordinal))) or sentinel,
    )
    monkeypatch.setattr(sparse_mla_strided, "load_programs", lambda _p: None)
    big_caps = sparse_mla_strided.Caps(
        device="cuda:3",
        num_q_heads=16,
        tp_size=8,
        max_q_rows=4,
        num_cache_blocks=64,
        max_physical_records=8192,
        use_cuda_graph=True,
    )
    p = sparse_mla_strided.plan(big_caps)
    st = p._materialize(SimpleNamespace(config=None), dev)
    assert len(seen) == 1
    assert seen[0][0].device == torch.device("cpu")
    assert seen[0][0].num_cache_blocks == 1
    assert seen[0][0].max_physical_records == sparse_mla_strided.BLOCK_SIZE
    assert seen[0][0].use_cuda_graph is False
    assert st.layout.caps == big_caps
    assert p.query.num_cache_blocks == 64
    assert p.query.max_physical_records == 8192
    assert p.query.use_cuda_graph is True


@pytest.mark.skipif(
    not _cuda_enabled(),
    reason="Requires SM120/SM121 CUDA GPU and FLARE_RUN_CUDA_TESTS=1",
)
@torch.inference_mode()
def test_strided_sparse_mla_shared_compile_cuda_parity(tmp_path) -> None:
    """Verify two strided sparse-MLA plans with different pool sizes share one compilation on GPU."""
    from b12x._lib.compiler import clear_compile_cache
    from tests.experimental.b12x.conftest import require_b12x

    device = require_b12x()
    torch.manual_seed(20261229)
    rows = 2
    caps_a = sparse_mla_strided.Caps(
        device=device,
        num_q_heads=16,
        tp_size=8,
        max_q_rows=rows,
        num_cache_blocks=4,
        max_physical_records=256,
        use_cuda_graph=False,
    )
    caps_b = sparse_mla_strided.Caps(
        device=device,
        num_q_heads=16,
        tp_size=8,
        max_q_rows=rows,
        num_cache_blocks=12,
        max_physical_records=1024,
        use_cuda_graph=True,
    )
    plan_a = sparse_mla_strided.plan(caps_a)
    plan_b = sparse_mla_strided.plan(caps_b)

    clear_compile_cache()
    sparse_mla_strided.compile_strided_sparse_mla.cache_clear()
    try:
        q = (torch.randn(rows, 16, 576, device=device) * 0.1).to(torch.bfloat16)
        cache_small = (torch.randn(4, 64, 1088, device=device) * 10).to(
            sparse_mla_strided.FP8
        )
        cache_big = torch.empty(
            12, 64, 1088, dtype=sparse_mla_strided.FP8, device=device
        )
        cache_big[:4].copy_(cache_small)
        cache_big[4:].zero_()
        selected = torch.full((rows, 2048), -1, dtype=torch.int32, device=device)
        counts = torch.tensor([64, 128], dtype=torch.int32, device=device)
        selected[0, :64] = torch.arange(64, dtype=torch.int32, device=device)
        selected[1, :128] = torch.arange(128, dtype=torch.int32, device=device)
        cu = torch.arange(rows + 1, dtype=torch.int32, device=device)
        q_scale = torch.tensor(0.01, dtype=torch.float32, device=device)
        kv_scale = torch.tensor(0.01, dtype=torch.float32, device=device)
        out_a = torch.full(
            (rows, 16, 512), float("nan"), dtype=torch.bfloat16, device=device
        )
        out_b = torch.full(
            (rows, 16, 512), float("nan"), dtype=torch.bfloat16, device=device
        )
        states: dict[str, object] = {}
        bindings: dict[str, object] = {}

        def _make_prep(name: str, kv: torch.Tensor, out: torch.Tensor):
            def _prep(state):
                states[name] = state
                (spec,) = state.scratch_specs()
                scratch = torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
                binding = state.bind(
                    scratch=scratch,
                    q=q,
                    kv_cache=kv,
                    output=out,
                    selected_indices=selected,
                    selected_counts=counts,
                    cu_seqlens_q=cu,
                    kv_scale=kv_scale,
                    q_scale=q_scale,
                )
                state.prime(binding)
                bindings[name] = binding
                return PreparedCall(
                    run=lambda: state.run(binding),
                    output=binding.native.output,
                    owners=(scratch, binding),
                )

            return _prep

        session = PreparationSession(
            device=device,
            autotune=False,
            cache_dir=str(tmp_path),
            compile_workers=1,
        )
        result = session.prepare(
            (
                plan_a.request(
                    name="strided-a", prepare_call=_make_prep("a", cache_small, out_a)
                ),
                plan_b.request(
                    name="strided-b", prepare_call=_make_prep("b", cache_big, out_b)
                ),
            )
        )
        try:
            session.freeze()
            assert states["a"]._compiled is states["b"]._compiled
            assert states["a"].layout.caps.num_cache_blocks == 4
            assert states["b"].layout.caps.num_cache_blocks == 12

            out_a.fill_(float("nan"))
            out_b.fill_(float("nan"))
            act_a, lse_a = sparse_mla_strided.run_decode(
                binding=replace(bindings["a"], plan=plan_a)
            )
            act_b, lse_b = sparse_mla_strided.run_decode(
                binding=replace(bindings["b"], plan=plan_b)
            )
            torch.cuda.synchronize(device)
            assert torch.isfinite(act_a).all()
            assert torch.equal(act_a, act_b)
            assert torch.equal(lse_a, lse_b)

            # Verify plan_a still enforces its smaller num_cache_blocks=4 capacity.
            (spec_a,) = states["a"].scratch_specs()
            scratch_a = torch.empty(
                spec_a.shape, dtype=spec_a.dtype, device=spec_a.device
            )
            with pytest.raises(ValueError, match="kv_cache must be E4M3 with shape"):
                states["a"].bind(
                    scratch=scratch_a,
                    q=q,
                    kv_cache=cache_big,
                    output=out_a,
                    selected_indices=selected,
                    selected_counts=counts,
                    cu_seqlens_q=cu,
                    kv_scale=kv_scale,
                    q_scale=q_scale,
                )
        finally:
            result.close()
            session.close()
    finally:
        sparse_mla_strided.compile_strided_sparse_mla.cache_clear()
        clear_compile_cache()


@pytest.mark.skipif(
    not _cuda_enabled(),
    reason="Requires SM120/SM121 CUDA GPU and FLARE_RUN_CUDA_TESTS=1",
)
@torch.inference_mode()
def test_ep_moe_shared_compile_cuda_parity(tmp_path) -> None:
    """Verify two EP MoE plans with distinct expert_maps and max_tokens share one compile on GPU."""
    from b12x._lib.compiler import clear_compile_cache
    from b12x._lib.intrinsics.reference import swizzle_block_scale
    from b12x.testing.reference.helpers import prepare_tp_moe_fp4_experts
    from tests.experimental.b12x.conftest import require_b12x

    device = require_b12x()
    device = torch.device(
        "cuda",
        torch.cuda.current_device() if device.index is None else device.index,
    )
    torch.manual_seed(20261230)
    m, topk, global_e, local_e, h, inter = 4, 2, 8, 4, 128, 128
    a = (torch.randn((m, h), dtype=torch.bfloat16, device=device) * 0.25).contiguous()
    w13 = torch.randint(
        0, 256, (local_e, 2 * inter, h // 2), dtype=torch.uint8, device=device
    )
    w2 = torch.randint(
        0, 256, (local_e, h, inter // 2), dtype=torch.uint8, device=device
    )
    w13_scale = swizzle_block_scale(
        (torch.rand(local_e, 2 * inter, h // 16, device=device) * 0.25 + 0.03125).to(
            torch.float8_e4m3fn
        )
    )
    w2_scale = swizzle_block_scale(
        (torch.rand(local_e, h, inter // 16, device=device) * 0.25 + 0.03125).to(
            torch.float8_e4m3fn
        )
    )
    w13_alpha = (torch.rand(local_e, device=device) * 0.1 + 0.05).float()
    w2_alpha = (torch.rand(local_e, device=device) * 0.1 + 0.05).float()
    unit = torch.ones(local_e, dtype=torch.float32, device=device)
    experts = prepare_tp_moe_fp4_experts(
        a=a,
        a1_gscale=unit,
        w1_fp4=w13,
        w1_blockscale=w13_scale,
        w1_alphas=w13_alpha,
        a2_gscale=unit,
        w2_fp4=w2,
        w2_blockscale=w2_scale,
        w2_alphas=w2_alpha,
        activation="silu",
        quant_mode="w4a16",
    )
    emap_a = public_ep_moe.prepare_expert_map(
        torch.tensor([0, -1, 1, -1, 2, -1, 3, -1], dtype=torch.int32, device=device),
        local_num_experts=local_e,
        global_num_experts=global_e,
        device=device,
    )
    emap_b = public_ep_moe.prepare_expert_map(
        torch.tensor([0, -1, 1, -1, 2, -1, 3, -1], dtype=torch.int32, device=device),
        local_num_experts=local_e,
        global_num_experts=global_e,
        device=device,
    )
    assert emap_a.tensor.data_ptr() != emap_b.tensor.data_ptr()

    topk_ids = torch.tensor(
        [[0, 2], [2, 4], [4, 6], [0, 6]], dtype=torch.int32, device=device
    )
    topk_weights = torch.full((m, topk), 0.5, dtype=torch.float32, device=device)
    out_a = torch.full((m, h), float("nan"), dtype=torch.bfloat16, device=device)
    out_b = torch.full((m, h), float("nan"), dtype=torch.bfloat16, device=device)

    plan_a = public_ep_moe.plan(
        public_ep_moe.Caps(
            max_tokens=m,
            num_topk=topk,
            global_num_experts=global_e,
            device=device,
            weight_plan=experts.plan,
        ),
        expert_map=emap_a,
        invocation=ep_prep.invocation_from_tensors(
            a=a,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            output=out_a,
            expert_map=emap_a,
        ),
    )
    plan_b = public_ep_moe.plan(
        public_ep_moe.Caps(
            max_tokens=16,
            num_topk=topk,
            global_num_experts=global_e,
            device=device,
            weight_plan=experts.plan,
        ),
        expert_map=emap_b,
        invocation=FrozenMapping(
            {
                **dict(
                    ep_prep.invocation_from_tensors(
                        a=a,
                        topk_ids=topk_ids,
                        topk_weights=topk_weights,
                        output=out_b,
                        expert_map=emap_b,
                    )
                ),
                "token_counts": (m,),
            }
        ),
    )

    clear_compile_cache()
    ep_prep.compile_ep_moe.cache_clear()
    try:
        states: dict[str, object] = {}

        def _capture_state(name: str):
            def _prep(st):
                states[name] = st
                return PreparedCall(run=lambda: None, produce=lambda: None)

            return _prep

        session = PreparationSession(
            device=device,
            autotune=False,
            prime=False,
            cache_dir=str(tmp_path),
            compile_workers=1,
        )
        result = session.prepare(
            (
                plan_a.request(name="ep-a", prepare_call=_capture_state("a")),
                plan_b.request(
                    name="ep-b",
                    prepare_calls={
                        m: _capture_state("b4"),
                        16: _capture_state("b16"),
                    },
                ),
            )
        )
        try:
            session.freeze()
            st_a = states["a"]
            st_b4 = states["b4"]
            assert st_a.launch is st_b4.launch
            assert st_a.topk_sum_launch is st_b4.topk_sum_launch
            assert st_a.route_pack_launch is st_b4.route_pack_launch
            assert st_a.expert_map is emap_a
            assert st_b4.expert_map is emap_b

            scratch_a = torch.empty(
                st_a.layout.scratch_specs()[0].shape,
                dtype=st_a.layout.scratch_specs()[0].dtype,
                device=device,
            )
            scratch_b = torch.empty(
                st_b4.layout.scratch_specs()[0].shape,
                dtype=st_b4.layout.scratch_specs()[0].dtype,
                device=device,
            )
            bind_a = st_a.bind(
                a=a,
                experts=experts,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                output=out_a,
                scratch=scratch_a,
                expert_map=emap_a,
            )
            bind_b = st_b4.bind(
                a=a,
                experts=experts,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                output=out_b,
                scratch=scratch_b,
                expert_map=emap_b,
            )
            st_a.run(bind_a)
            st_b4.run(bind_b)
            torch.cuda.synchronize(device)
            assert torch.isfinite(out_a).all()
            assert torch.equal(out_a, out_b)

            # Verify expert_map owner isolation is preserved.
            with pytest.raises(ValueError, match="declared expert_map owner"):
                st_a.bind(
                    a=a,
                    experts=experts,
                    topk_weights=topk_weights,
                    topk_ids=topk_ids,
                    output=out_a,
                    scratch=scratch_a,
                    expert_map=emap_b,
                )
        finally:
            result.close()
            session.close()
    finally:
        ep_prep.compile_ep_moe.cache_clear()
        clear_compile_cache()


@pytest.mark.skipif(
    not _cuda_enabled(),
    reason="Requires SM120/SM121 CUDA GPU and FLARE_RUN_CUDA_TESTS=1",
)
def test_pcie_dma_shared_compile_cuda_cache(tmp_path) -> None:
    """Verify two DMA plans with distinct ranks/shapes share one real SM12x DmaLaunchers compilation."""
    from b12x._lib.compiler import clear_compile_cache
    from tests.experimental.b12x.conftest import require_b12x

    device = require_b12x()
    dev = torch.device(
        "cuda",
        torch.cuda.current_device() if device.index is None else device.index,
    )
    rt0 = _fake_dma_runtime(
        world_size=2,
        rank=0,
        wire_mode="",
        max_bytes=1 << 20,
        shard_capacity=1 << 18,
        device=str(dev),
    )
    rt1 = _fake_dma_runtime(
        world_size=2,
        rank=1,
        wire_mode="",
        max_bytes=2 << 20,
        shard_capacity=1 << 19,
        device=str(dev),
    )
    q0 = dma_prep.query_from_metadata(rt0, shape=(16, 4096), dtype=torch.bfloat16)
    q1 = dma_prep.query_from_metadata(rt1, shape=(64, 4096), dtype=torch.float16)
    plan0 = dma_prep.plan(q0, runtime=rt0)
    plan1 = dma_prep.plan(q1, runtime=rt1)

    clear_compile_cache()
    dma_prep.compile_dma_surface.cache_clear()
    try:
        states: dict[str, object] = {}

        def _capture_state(name: str):
            def _prep(st):
                states[name] = st
                return PreparedCall(run=lambda: None, produce=lambda: None)

            return _prep

        session = PreparationSession(
            device=device,
            autotune=False,
            prime=False,
            cache_dir=str(tmp_path),
            compile_workers=1,
        )
        result = session.prepare(
            (
                plan0.request(name="dma-r0", prepare_call=_capture_state("r0")),
                plan1.request(name="dma-r1", prepare_call=_capture_state("r1")),
            )
        )
        try:
            session.freeze()
            assert states["r0"].launchers is states["r1"].launchers
            assert states["r0"].query.rank == 0
            assert states["r1"].query.rank == 1
        finally:
            result.close()
            session.close()
    finally:
        dma_prep.compile_dma_surface.cache_clear()
        clear_compile_cache()
