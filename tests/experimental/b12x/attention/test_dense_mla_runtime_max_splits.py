# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Runtime-bound ``max_splits`` compilation sharing and SM121 wave-aligned split rungs for dense MLA."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from b12x.attention import dense_mla
from b12x.attention.dense_mla import _preparation as dm_prep
from b12x.attention.dense_mla._scratch import (
    _dense_mla_scratch_layout,
    _merge_weight_capacity,
)
from b12x.attention.dense_mla._tuning import (
    DenseMlaConfig,
    TUNING,
    _split_capacity,
)
from b12x.preparation import (
    DetectedDevice,
    DeviceIdentity,
    ParameterBinding,
    PreparationSession,
    PreparedCall,
    plan_compile_jobs,
)
from b12x.preparation._efficiency import AutotuneEffort

from ..conftest import require_b12x
from .test_dense_mla import QK_DIM, VALUE_DIM, _assert_matches

_SM121 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
_SM120 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000")
_SM103 = DeviceIdentity("nvidia", (10, 3), 160, "Synthetic SM103")


def _caps(
    *,
    mode: str = "decode",
    kv_dtype: torch.dtype = torch.bfloat16,
    heads: int = 128,
    batch: int = 2,
    q_per_req: int = 1,
    kv_tokens: int = 4096,
    budget: dense_mla.Budget | None = None,
    device: str | torch.device = "cpu",
    use_cuda_graph: bool = False,
) -> dense_mla.Caps:
    page_size = 64
    pages_per_req = kv_tokens // page_size
    return dense_mla.Caps(
        device=device,
        mode=mode,
        kv_dtype=kv_dtype,
        q_dtype=kv_dtype,
        num_q_heads=heads,
        page_size=page_size,
        max_total_q=batch * q_per_req,
        max_batch=batch,
        max_cache_tokens=kv_tokens,
        max_page_table_width=pages_per_req,
        num_cache_pages=batch * pages_per_req,
        budget=budget,
        use_cuda_graph=use_cuda_graph,
    )


def test_tuning_contract_binds_split_kv_compile_and_max_splits_runtime() -> None:
    knobs = {knob.name: knob for knob in TUNING.knobs}
    assert set(knobs) == {"split_kv", "max_splits"}
    assert knobs["split_kv"].binding is ParameterBinding.COMPILE
    assert knobs["max_splits"].binding is ParameterBinding.RUNTIME
    assert dict(knobs["max_splits"].when) == {"split_kv": True}
    assert knobs["max_splits"].otherwise == 1
    assert TUNING.candidate_contract_version == 6


def test_compile_jobs_deduplicate_all_split_configs_to_two_jobs() -> None:
    caps = _caps(
        mode="verify",
        kv_dtype=torch.float8_e4m3fn,
        batch=2,
        q_per_req=4,
        kv_tokens=8192,
    )
    plan = dense_mla.plan(caps)
    detected = DetectedDevice(0, _SM121)

    default_candidates = [
        cfg
        for _, cfg in TUNING.eligible_plan(
            replace(plan.query, autotune_effort=AutotuneEffort.DEFAULT.value), _SM121
        ).candidates
    ]
    split_candidates = [cfg for cfg in default_candidates if cfg.max_splits > 1]
    assert len(split_candidates) >= 5

    split_jobs_list = [
        plan_compile_jobs(plan, cfg, detected) for cfg in split_candidates
    ]
    split_jobs = split_jobs_list[0]
    assert all(jobs == split_jobs for jobs in split_jobs_list)

    unsplit_jobs = plan_compile_jobs(plan, DenseMlaConfig(max_splits=1), detected)
    assert unsplit_jobs != split_jobs
    assert len(unsplit_jobs) == 1
    assert len(split_jobs) == 1


def test_capacity_one_collapses_to_unsplit_single_candidate() -> None:
    caps = _caps(
        mode="decode",
        kv_dtype=torch.bfloat16,
        batch=1,
        q_per_req=1,
        kv_tokens=64,
        budget=dense_mla.Budget(max_splits=1),
    )
    plan = dense_mla.plan(caps)
    assert _split_capacity(plan.query) == 1
    for device in (_SM121, _SM120, _SM103, None):
        for effort in (
            AutotuneEffort.OFF,
            AutotuneEffort.DEFAULT,
            AutotuneEffort.AUDIT,
        ):
            q = replace(plan.query, autotune_effort=effort.value)
            eligible = [cfg for _, cfg in TUNING.eligible_plan(q, device).candidates]
            assert eligible == [DenseMlaConfig(max_splits=1)]


def test_sm121_adds_wave_aligned_rungs_without_changing_other_arches_or_off() -> None:
    caps = _caps(
        mode="decode",
        kv_dtype=torch.bfloat16,
        heads=128,
        batch=2,
        q_per_req=1,
        kv_tokens=8192,
    )
    q = dense_mla.plan(caps).query
    assert _split_capacity(q) >= 48

    sm121_default = {
        cfg.max_splits
        for _, cfg in TUNING.eligible_plan(
            replace(q, autotune_effort=AutotuneEffort.DEFAULT.value), _SM121
        ).candidates
    }
    assert {1, 3, 6, 12, 24, 48}.issubset(sm121_default)

    sm121_off = {
        cfg
        for _, cfg in TUNING.eligible_plan(
            replace(q, autotune_effort=AutotuneEffort.OFF.value), _SM121
        ).candidates
    }
    assert sm121_off == {TUNING.default_config(q, _SM121)}

    for other in (_SM120, _SM103, None):
        other_default = {
            cfg.max_splits
            for _, cfg in TUNING.eligible_plan(
                replace(q, autotune_effort=AutotuneEffort.DEFAULT.value), other
            ).candidates
        }
        assert TUNING.default_config(q, other).max_splits in other_default
        if other is not None:
            # Wave-aligned SM121 rungs (3, 6, 12, 24, 48) are only injected on SM121
            # unless already equal to a quotient/default for the other arch.
            assert (
                48 not in other_default
                or TUNING.default_config(q, other).max_splits == 48
            )


def test_merge_weight_capacity_invariant_across_max_splits() -> None:
    caps = _caps(
        mode="verify",
        kv_dtype=torch.float8_e4m3fn,
        batch=2,
        q_per_req=4,
        kv_tokens=8192,
    )
    q = dense_mla.plan(caps).query
    expected_bucket = _merge_weight_capacity(_split_capacity(q))
    assert expected_bucket == 256

    layouts = {
        ms: _dense_mla_scratch_layout(caps, num_splits=ms)
        for ms in (2, 3, 6, 12, 24, 48)
    }
    assert {layout.merge_weight_capacity for layout in layouts.values()} == {
        expected_bucket
    }
    assert _dense_mla_scratch_layout(caps, num_splits=1).merge_weight_capacity == 1
    assert _merge_weight_capacity(16384) == 16384


def test_compile_spec_hashes_are_invariant_across_split_counts() -> None:
    from b12x.attention.dense_mla import _kernel as dm_kernel
    from b12x.attention.dense_mla._scratch import _materialize as materialize_scratch

    caps = _caps(
        mode="verify",
        kv_dtype=torch.bfloat16,
        heads=16,
        batch=2,
        q_per_req=4,
        kv_tokens=2048,
        device="cpu",
    )
    output = torch.empty((8, 16, VALUE_DIM), dtype=torch.bfloat16)

    # Check partial_output tensor_compile_fact + merge spec agree across split counts.
    merge_keys = set()
    for ms in (2, 3, 6, 12, 24):
        layout = _dense_mla_scratch_layout(caps, num_splits=ms)
        storage = torch.empty(layout.nbytes, dtype=torch.uint8)
        scratch = materialize_scratch(caps, storage, layout)
        assert scratch.partial_output is not None
        assert scratch.partial_output.shape[2] == ms
        spec = dm_kernel.KernelCompileSpec.from_fields(
            "attention.dense_mla.merge",
            7,
            dm_kernel.key_field("weight_capacity", scratch.merge_weight_capacity),
            dm_kernel.key_field("heads", scratch.num_q_heads),
            dm_kernel.key_field("v_head_dim", scratch.v_head_dim),
            *dm_kernel._partial_key_fields(scratch),
            dm_kernel.KeyField(
                "partial_output",
                dm_kernel.tensor_compile_fact(
                    "partial_output",
                    scratch.partial_output,
                    dims=(
                        dm_kernel.DimKey.capacity(scratch.max_total_q),
                        dm_kernel.DimKey.exact(scratch.num_q_heads),
                        dm_kernel.DimKey.dynamic(),
                        dm_kernel.DimKey.exact(scratch.v_head_dim),
                    ),
                    strides=(
                        dm_kernel.DimKey.dynamic(),
                        dm_kernel.DimKey.dynamic(),
                        dm_kernel.DimKey.exact(scratch.v_head_dim),
                        dm_kernel.DimKey.exact(1),
                    ),
                ),
            ),
            dm_kernel.tensor_key(
                "output",
                output,
                dims=(
                    dm_kernel.DimKey.dynamic(),
                    dm_kernel.DimKey.exact(scratch.num_q_heads),
                    dm_kernel.DimKey.exact(scratch.v_head_dim),
                ),
            ),
        )
        merge_keys.add(spec.hash_key)
    assert len(merge_keys) == 1


def _make_mla_inputs(
    *,
    device: torch.device,
    mode: str,
    kv_dtype: torch.dtype,
    heads: int,
    batch: int,
    q_per_req: int,
    kv_tokens: int,
) -> tuple[dense_mla.Caps, dict[str, torch.Tensor]]:
    torch.manual_seed(20261228)
    page_size = 64
    pages_per_req = kv_tokens // page_size
    total_pages = batch * pages_per_req
    total_q = batch * q_per_req
    caps = dense_mla.Caps(
        device=device,
        mode=mode,
        kv_dtype=kv_dtype,
        q_dtype=kv_dtype,
        num_q_heads=heads,
        page_size=page_size,
        max_total_q=total_q,
        max_batch=batch,
        max_cache_tokens=kv_tokens,
        max_page_table_width=pages_per_req,
        num_cache_pages=total_pages,
        use_cuda_graph=True,
    )
    if kv_dtype == torch.float8_e4m3fn:
        q = (torch.randn(total_q, heads, QK_DIM, device=device) * 4.0).to(kv_dtype)
        kv_cache = (
            torch.randn(total_pages, page_size, QK_DIM, device=device) * 4.0
        ).to(kv_dtype)
        q_scale = torch.tensor(0.02, dtype=torch.float32, device=device)
        kv_scale = torch.tensor(0.02, dtype=torch.float32, device=device)
    else:
        q = (torch.randn(total_q, heads, QK_DIM, device=device) * 0.1).to(kv_dtype)
        kv_cache = (
            torch.randn(total_pages, page_size, QK_DIM, device=device) * 0.1
        ).to(kv_dtype)
        q_scale = None
        kv_scale = None
    page_table = torch.arange(total_pages, dtype=torch.int32, device=device).view(
        batch, pages_per_req
    )
    cache_seqlens = torch.tensor(
        [max(64, kv_tokens - i * 137) for i in range(batch)],
        dtype=torch.int32,
        device=device,
    )
    cu_seqlens_q = torch.arange(
        0, total_q + 1, q_per_req, dtype=torch.int32, device=device
    )
    output = torch.empty(total_q, heads, VALUE_DIM, dtype=torch.bfloat16, device=device)
    tensors = {
        "q": q,
        "kv_cache": kv_cache,
        "output": output,
        "page_table": page_table,
        "cache_seqlens": cache_seqlens,
        "cu_seqlens_q": cu_seqlens_q,
        "kv_scale": kv_scale,
        "q_scale": q_scale,
    }
    return caps, tensors


@pytest.mark.parametrize(
    ("mode", "kv_dtype", "batch", "q_per_req", "kv_tokens"),
    [
        ("decode", torch.bfloat16, 2, 1, 1024),
        ("verify", torch.float8_e4m3fn, 2, 4, 1024),
    ],
)
@torch.inference_mode()
def test_runtime_max_splits_compiles_at_most_twice_and_replays_in_cuda_graph(
    monkeypatch,
    mode: str,
    kv_dtype: torch.dtype,
    batch: int,
    q_per_req: int,
    kv_tokens: int,
) -> None:
    device = require_b12x()
    caps, tensors = _make_mla_inputs(
        device=device,
        mode=mode,
        kv_dtype=kv_dtype,
        heads=16,
        batch=batch,
        q_per_req=q_per_req,
        kv_tokens=kv_tokens,
    )
    expected_out, expected_lse = dense_mla.reference(
        tensors["q"],
        tensors["kv_cache"],
        tensors["page_table"],
        tensors["cache_seqlens"],
        tensors["cu_seqlens_q"],
        kv_scale=tensors["kv_scale"],
        q_scale=tensors["q_scale"],
    )

    compile_calls: list[tuple[bool, int]] = []
    orig_compile = dm_prep.compile_dense_mla

    def counting_compile(query_payload, config_payload, ordinal):
        compile_calls.append(
            (int(config_payload["max_splits"]) > 1, int(config_payload["max_splits"]))
        )
        return orig_compile(query_payload, config_payload, ordinal)

    monkeypatch.setattr(dm_prep, "compile_dense_mla", counting_compile)

    plan = dense_mla.plan(caps)
    q_seed = tensors["q"].clone()

    def make_call(state):
        (scratch_spec,) = state.scratch_specs()
        scratch = torch.empty(
            scratch_spec.shape, dtype=scratch_spec.dtype, device=scratch_spec.device
        )
        binding = state.bind(scratch=scratch, **tensors)
        state.prime(binding)
        return PreparedCall(
            run=lambda: state.run(binding),
            output=tensors["output"],
            produce=lambda: tensors["q"].copy_(q_seed),
            owners=(scratch, binding),
        )

    session = PreparationSession(
        device=device,
        autotune=True,
        compile_workers=0,
        rounds=2,
        samples=3,
    )
    result = None
    try:
        result = session.prepare(
            (
                plan.request(
                    name=f"runtime-mla-{mode}-{kv_dtype}",
                    prepare_call=make_call,
                    benchmark_call=make_call,
                ),
            )
        )
        session.freeze()
        distinct_compile_configs = set(compile_calls)
        assert distinct_compile_configs.issubset({(False, 1), (True, 2)})
        assert len(distinct_compile_configs) <= 2

        (scratch_spec,) = plan.scratch_specs()
        scratch = torch.empty(
            scratch_spec.shape, dtype=scratch_spec.dtype, device=scratch_spec.device
        )
        binding = dense_mla.bind(plan, scratch=scratch, **tensors)
        actual_out, actual_lse = dense_mla.run(binding=binding)
        _assert_matches(actual_out, actual_lse, expected_out, expected_lse)

        # Verify CUDA graph capture + replay matches reference.
        tensors["output"].zero_()
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph):
                graph_out, graph_lse = dense_mla.run(binding=binding)
            graph.replay()
            _assert_matches(graph_out, graph_lse, expected_out, expected_lse)
        finally:
            graph.reset()
    finally:
        if result is not None:
            result.close()
        session.close()


@torch.inference_mode()
def test_multiple_runtime_max_splits_share_compiled_split_kernel_and_match_reference() -> (
    None
):
    device = require_b12x()
    caps, tensors = _make_mla_inputs(
        device=device,
        mode="verify",
        kv_dtype=torch.bfloat16,
        heads=16,
        batch=2,
        q_per_req=4,
        kv_tokens=1024,
    )
    expected_out, expected_lse = dense_mla.reference(
        tensors["q"],
        tensors["kv_cache"],
        tensors["page_table"],
        tensors["cache_seqlens"],
        tensors["cu_seqlens_q"],
    )

    # Exercise distinct runtime max_splits values including non-power-of-two SM121 rungs.
    for ms in (1, 2, 3, 6, 12):
        plan = dense_mla.plan(caps, override=DenseMlaConfig(max_splits=ms))

        def make_call(state):
            (scratch_spec,) = state.scratch_specs()
            scratch = torch.empty(
                scratch_spec.shape, dtype=scratch_spec.dtype, device=scratch_spec.device
            )
            binding = state.bind(scratch=scratch, **tensors)
            state.prime(binding)
            return PreparedCall(
                run=lambda: state.run(binding),
                output=tensors["output"],
                owners=(scratch, binding),
            )

        session = PreparationSession(device=device, autotune=False, compile_workers=0)
        result = None
        try:
            result = session.prepare(
                (plan.request(name=f"ms-{ms}", prepare_call=make_call),)
            )
            (scratch_spec,) = plan.scratch_specs()
            scratch = torch.empty(
                scratch_spec.shape, dtype=scratch_spec.dtype, device=scratch_spec.device
            )
            binding = dense_mla.bind(plan, scratch=scratch, **tensors)
            assert binding.active_splits == ms
            out, lse = dense_mla.run(binding=binding)
            _assert_matches(out, lse, expected_out, expected_lse)
        finally:
            if result is not None:
                result.close()
            session.close()
