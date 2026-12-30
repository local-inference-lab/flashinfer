# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM121 default-effort max_splits Pareto pruning tests for dense MLA."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from b12x.attention import dense_mla
from b12x.attention.dense_mla._tuning import (
    DenseMlaConfig,
    TUNING,
    _partial_scratch_bytes,
    _split_capacity,
)
from b12x.preparation import (
    DeviceIdentity,
    PreparationSession,
    PreparedCall,
    detect_device,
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
    kv_dtype: torch.dtype = torch.float8_e4m3fn,
    heads: int = 128,
    batch: int = 1,
    q_per_req: int = 1,
    kv_tokens: int = 65536,
    budget: dense_mla.Budget | None = None,
    device: str | torch.device = "cpu",
    use_cuda_graph: bool = True,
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


@pytest.mark.cpu_only
def test_dense_mla_contract_version_bumped_for_sm121_effort_pruning() -> None:
    assert TUNING.candidate_contract_version == 7


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("mode", "kv_dtype", "heads", "batch", "q_per_req", "kv_tokens"),
    [
        ("decode", torch.float8_e4m3fn, 128, 1, 1, 16384),
        ("decode", torch.float8_e4m3fn, 128, 1, 1, 65536),
        ("decode", torch.float8_e4m3fn, 128, 1, 1, 131072),
        ("decode", torch.bfloat16, 128, 4, 1, 65536),
        ("decode", torch.float8_e4m3fn, 128, 8, 1, 65536),
        ("decode", torch.bfloat16, 16, 1, 1, 131072),
        ("verify", torch.float8_e4m3fn, 128, 2, 4, 65536),
        ("extend", torch.float8_e4m3fn, 128, 4, 64, 32768),
    ],
)
def test_sm121_default_effort_prunes_oversubscribed_splits_and_preserves_invariants(
    mode: str,
    kv_dtype: torch.dtype,
    heads: int,
    batch: int,
    q_per_req: int,
    kv_tokens: int,
) -> None:
    plan = dense_mla.plan(
        _caps(
            mode=mode,
            kv_dtype=kv_dtype,
            heads=heads,
            batch=batch,
            q_per_req=q_per_req,
            kv_tokens=kv_tokens,
        )
    )
    q = plan.query
    capacity = _split_capacity(q)
    default_cfg = TUNING.default_config(q, _SM121)

    default_cfgs = [
        cfg
        for _, cfg in TUNING.choices(
            replace(q, autotune_effort=AutotuneEffort.DEFAULT.value), _SM121
        )
    ]
    off_cfgs = [
        cfg
        for _, cfg in TUNING.choices(
            replace(q, autotune_effort=AutotuneEffort.OFF.value), _SM121
        )
    ]
    default_splits = {cfg.max_splits for cfg in default_cfgs}

    # Bounded SM121 Pareto ladder: <= 17 splits and max_splits <= 2 * sm_count.
    assert len(default_splits) <= 17
    assert max(default_splits) <= max(2 * _SM121.sm_count, default_cfg.max_splits)
    assert {
        1,
        2,
        3,
        4,
        6,
        8,
        9,
        12,
        15,
        16,
        18,
        24,
        32,
        36,
        48,
        64,
        96,
    } <= default_splits
    assert default_cfg in default_cfgs
    assert off_cfgs == [default_cfg]

    # Peak partial scratch stays bounded by the 2 * sm_count cap instead of
    # exploding to capacity (e.g. 2048 splits at 128K context).
    peak_default_scratch = max(_partial_scratch_bytes(q, s) for s in default_splits)
    peak_unpruned_scratch = _partial_scratch_bytes(q, capacity)
    assert peak_default_scratch * 2 < peak_unpruned_scratch

    # Audit effort and explicit override still expose the full legal domain up
    # to capacity.
    audit_q = replace(q, autotune_effort=AutotuneEffort.AUDIT.value)
    for high_split in (97, 171, capacity):
        if high_split <= capacity:
            cfg = DenseMlaConfig(max_splits=high_split)
            assert (
                TUNING.lower(
                    audit_q, _SM121, {"split_kv": True, "max_splits": high_split}
                )
                == cfg
            )
            assert TUNING.configure(q, device=_SM121, override=cfg).pinned == cfg


@pytest.mark.cpu_only
def test_sm121_pruning_respects_small_capacities_and_caller_budgets() -> None:
    for kv_tokens, budget, expected_cap in (
        (64, None, 1),
        (512, None, 8),
        (1024, None, 16),
        (65536, dense_mla.Budget(max_splits=12), 12),
        (65536, dense_mla.Budget(max_partial_rows=10), 10),
    ):
        q = dense_mla.plan(_caps(kv_tokens=kv_tokens, budget=budget)).query
        splits = {
            cfg.max_splits
            for _, cfg in TUNING.choices(
                replace(q, autotune_effort=AutotuneEffort.DEFAULT.value), _SM121
            )
        }
        assert max(splits) <= expected_cap
        assert TUNING.default_config(q, _SM121).max_splits in splits


@pytest.mark.cpu_only
@pytest.mark.parametrize("device", [_SM120, _SM103, None])
def test_non_sm121_devices_preserve_ceiling_quotient_default_domain(
    device: DeviceIdentity | None,
) -> None:
    q = dense_mla.plan(_caps(kv_tokens=65536)).query
    capacity = _split_capacity(q)
    splits = {
        cfg.max_splits
        for _, cfg in TUNING.choices(
            replace(q, autotune_effort=AutotuneEffort.DEFAULT.value), device
        )
    }
    expected_quotients = {(capacity + d - 1) // d for d in range(1, capacity + 1)}
    assert expected_quotients <= splits
    assert capacity in splits


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    ("mode", "kv_dtype", "batch", "q_per_req", "kv_tokens"),
    [
        ("decode", torch.float8_e4m3fn, 1, 1, 16384),
        ("verify", torch.float8_e4m3fn, 2, 4, 16384),
    ],
)
@torch.inference_mode()
def test_sm121_pruned_session_matches_reference(
    mode: str,
    kv_dtype: torch.dtype,
    batch: int,
    q_per_req: int,
    kv_tokens: int,
    tmp_path,
) -> None:
    device = require_b12x()
    detected = detect_device(device)
    heads = 16
    page_size = 64
    pages_per_req = kv_tokens // page_size
    total_pages = batch * pages_per_req
    total_q = batch * q_per_req

    torch.manual_seed(20261229)
    q = (torch.randn(total_q, heads, QK_DIM, device=device) * 4.0).to(kv_dtype)
    kv_cache = (torch.randn(total_pages, page_size, QK_DIM, device=device) * 4.0).to(
        kv_dtype
    )
    q_scale = torch.tensor(0.02, dtype=torch.float32, device=device)
    kv_scale = torch.tensor(0.02, dtype=torch.float32, device=device)
    page_table = torch.arange(total_pages, dtype=torch.int32, device=device).view(
        batch, pages_per_req
    )
    cache_seqlens = torch.full((batch,), kv_tokens, dtype=torch.int32, device=device)
    cu_seqlens_q = torch.arange(
        0, total_q + 1, q_per_req, dtype=torch.int32, device=device
    )
    output = torch.empty(total_q, heads, VALUE_DIM, dtype=torch.bfloat16, device=device)
    tensors = dict(
        q=q,
        kv_cache=kv_cache,
        output=output,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
        kv_scale=kv_scale,
        q_scale=q_scale,
    )
    expected_out, expected_lse = dense_mla.reference(
        q,
        kv_cache,
        page_table,
        cache_seqlens,
        cu_seqlens_q,
        kv_scale=kv_scale,
        q_scale=q_scale,
    )

    caps = _caps(
        mode=mode,
        kv_dtype=kv_dtype,
        heads=heads,
        batch=batch,
        q_per_req=q_per_req,
        kv_tokens=kv_tokens,
        device=device,
    )
    plan = dense_mla.plan(caps)
    if detected.identity.compute_capability == (12, 1):
        eligible = TUNING.eligible_plan(plan.query, detected.identity)
        assert len(eligible.candidates) <= 17

    q_seed = q.clone()

    def make_call(state):
        (scratch_spec,) = state.scratch_specs()
        scratch = torch.empty(
            scratch_spec.shape, dtype=scratch_spec.dtype, device=scratch_spec.device
        )
        binding = state.bind(scratch=scratch, **tensors)
        state.prime(binding)
        return PreparedCall(
            run=lambda: state.run(binding),
            output=output,
            produce=lambda: q.copy_(q_seed),
            owners=(scratch, binding),
        )

    with PreparationSession(
        device=device,
        autotune=True,
        cache_dir=str(tmp_path / "cache"),
        compile_workers=0,
        rounds=1,
        samples=2,
    ) as session:
        session.prepare(
            (
                plan.request(
                    name=f"sm121-pruned-{mode}",
                    prepare_call=make_call,
                    benchmark_call=make_call,
                ),
            )
        )
        session.freeze()
        (scratch_spec,) = plan.scratch_specs()
        scratch = torch.empty(
            scratch_spec.shape, dtype=scratch_spec.dtype, device=device
        )
        binding = dense_mla.bind(plan, scratch=scratch, **tensors)
        actual_out, actual_lse = dense_mla.run(binding=binding)
        _assert_matches(actual_out, actual_lse, expected_out, expected_lse)
