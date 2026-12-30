# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Equivalence-key deduplication tests for paged GQA tuning."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from b12x.attention import paged
from b12x.attention.paged import _tuning
from b12x.attention.paged.reference import paged_attention_reference
from b12x.preparation import (
    DeviceIdentity,
    FrozenMapping,
    PreparationSession,
    PreparedCall,
    detect_device,
)

from ..conftest import require_b12x

SM121 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
SM120 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000")
SM103 = DeviceIdentity("nvidia", (10, 3), 148, "SM103")
ALL_DEVICES = (SM121, SM120, SM103)


def _mock_cuda_device(
    monkeypatch: pytest.MonkeyPatch,
    device: DeviceIdentity,
) -> None:
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev: SimpleNamespace(multi_processor_count=device.sm_count),
    )
    monkeypatch.setattr(
        torch.cuda,
        "get_device_capability",
        lambda _dev: device.compute_capability,
    )


def _query(**changes) -> _tuning.GqaQuery:
    return replace(
        _tuning.GqaQuery(
            device="cuda:0",
            mode="decode",
            q_dtype="bfloat16",
            kv_dtype="float8_e4m3fn",
            q_heads=16,
            kv_heads=2,
            head_dim_qk=256,
            head_dim_vo=256,
            page_size=64,
            kv_cache_layout="separate",
            batch_size=4,
            query_len=1,
            cache_tokens=65536,
            window_left=-1,
            requested_graph_ctas_per_sm=None,
            requested_max_work_items=None,
            requested_max_partial_rows=None,
            force_split_kv=None,
            abi=FrozenMapping(),
            controls=FrozenMapping(),
            use_cuda_graph=True,
            autotune_effort="default",
        ),
        **changes,
    )


def _execution_fields(cfg: _tuning.GqaConfig) -> tuple[object, ...]:
    return (
        cfg.cta_tile_q,
        cfg.query_tiles_per_request,
        cfg.max_chunks_per_request,
        cfg.max_work_items,
        cfg.max_partial_rows,
        cfg.max_effective_kv_pages,
        cfg.worst_page_count,
        cfg.base_chunk_pages_runs,
        cfg.extend_bf16_wide_tile,
        cfg.extend_fp8_pv_repack,
        cfg.extend_fp8_kv_repack_d128,
    )


@pytest.mark.cpu_only
def test_paged_equivalence_key_contract_version_and_wiring() -> None:
    assert _tuning.TUNING.candidate_contract_version == 12
    assert _tuning.TUNING.equivalence_key is _tuning._equivalence_key


@pytest.mark.cpu_only
@pytest.mark.parametrize("device", ALL_DEVICES)
@pytest.mark.parametrize(
    ("name", "overrides"),
    [
        ("decode_fp8_b1_16k", dict(batch_size=1, cache_tokens=16384)),
        ("decode_fp8_b4_16k", dict(batch_size=4, cache_tokens=16384)),
        ("decode_fp8_b16_8k", dict(batch_size=16, cache_tokens=8192)),
        (
            "decode_bf16_d128_b4",
            dict(
                kv_dtype="bfloat16",
                head_dim_qk=128,
                head_dim_vo=128,
                batch_size=4,
                cache_tokens=8192,
            ),
        ),
        (
            "decode_laguna_fp8_b4",
            dict(
                q_heads=24,
                kv_heads=4,
                head_dim_qk=128,
                head_dim_vo=128,
                page_size=128,
                batch_size=4,
                cache_tokens=16384,
            ),
        ),
        (
            "decode_short_sm121",
            dict(
                head_dim_qk=128,
                head_dim_vo=128,
                batch_size=4,
                cache_tokens=256,
            ),
        ),
        (
            "verify_b1_q4",
            dict(
                mode="verify",
                q_heads=24,
                kv_heads=4,
                head_dim_qk=128,
                head_dim_vo=128,
                page_size=128,
                batch_size=1,
                query_len=4,
                cache_tokens=8192,
            ),
        ),
        (
            "verify_b4_q4",
            dict(
                mode="verify",
                q_heads=24,
                kv_heads=4,
                head_dim_qk=128,
                head_dim_vo=128,
                page_size=128,
                batch_size=4,
                query_len=4,
                cache_tokens=8192,
            ),
        ),
        (
            "extend_fp8_h256",
            dict(
                mode="extend",
                batch_size=1,
                query_len=4096,
                cache_tokens=16384,
                force_split_kv=False,
                requested_max_partial_rows=0,
            ),
        ),
        (
            "extend_bf16_h256",
            dict(
                mode="extend",
                kv_dtype="bfloat16",
                batch_size=1,
                query_len=4096,
                cache_tokens=16384,
                force_split_kv=False,
                requested_max_partial_rows=0,
            ),
        ),
    ],
)
def test_paged_equivalence_key_collapses_duplicates_and_preserves_invariants(
    monkeypatch: pytest.MonkeyPatch,
    device: DeviceIdentity,
    name: str,
    overrides: dict[str, object],
) -> None:
    del name
    _mock_cuda_device(monkeypatch, device)
    q = _query(**overrides)
    q_audit = replace(q, autotune_effort="audit")

    default_cfg = _tuning.TUNING.default_config(q, device)
    default_space = _tuning.TUNING.parameter_space(q, device)
    raw_default = [
        _tuning.TUNING.lower(q, device, p) for p in default_space.configurations()
    ]
    dedup_default = [cfg for _, cfg in _tuning.TUNING.choices(q, device)]
    dedup_audit = [cfg for _, cfg in _tuning.TUNING.choices(q_audit, device)]

    # Every dropped candidate must match a retained candidate on all execution
    # fields (and the B=1 verify two-wave bit).
    retained_keys = {_tuning._equivalence_key(q, device, cfg) for cfg in dedup_default}
    assert len(retained_keys) == len(dedup_default)
    for raw_cfg in raw_default:
        assert _tuning._equivalence_key(q, device, raw_cfg) in retained_keys

    # Deduplication strictly reduces redundant candidates across decode, verify,
    # and unsplit extend geometries.
    if q.cache_tokens >= 8192:
        assert len(dedup_default) < len(raw_default)

    # Default effort candidates remain a subset of audit effort candidates.
    assert set(dedup_default) <= set(dedup_audit)

    # graph_ctas_per_sm values remain an exact permutation of 1..maximum (never
    # leaking 3 or 6 above maximum on small-capacity queries).
    graph_values = default_space.knobs[0].values
    assert len(graph_values) == len(set(graph_values)) == max(graph_values)
    assert set(graph_values) == set(range(1, max(graph_values) + 1))

    # Whenever default_config is reachable in the raw default space, it must
    # remain the retained representative after deduplication.
    if default_cfg in raw_default:
        assert default_cfg in dedup_default
        assert default_cfg in dedup_audit
        q_off = replace(q, autotune_effort="off")
        assert [cfg for _, cfg in _tuning.TUNING.choices(q_off, device)] == [
            default_cfg
        ]


@pytest.mark.cpu_only
def test_paged_equivalence_key_preserves_laguna_b1_verify_two_wave_bit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_cuda_device(monkeypatch, SM121)
    q_b1 = _query(
        mode="verify",
        q_heads=24,
        kv_heads=4,
        head_dim_qk=128,
        head_dim_vo=128,
        page_size=128,
        batch_size=1,
        query_len=8,
        cache_tokens=16384,
    )
    q_b4 = replace(q_b1, batch_size=4)
    base_cfg = _tuning.TUNING.default_config(q_b1, SM121)
    cfg_r1 = replace(base_cfg, graph_ctas_per_sm=1)
    cfg_r2 = replace(base_cfg, graph_ctas_per_sm=2)
    cfg_r4 = replace(base_cfg, graph_ctas_per_sm=4)

    # B=1 verify preserves graph_ctas_per_sm == 1 vs >= 2 (Laguna two-wave bit),
    # while collapsing residencies >= 2 that share identical capacities.
    assert _tuning._equivalence_key(q_b1, SM121, cfg_r1) != _tuning._equivalence_key(
        q_b1, SM121, cfg_r2
    )
    assert _tuning._equivalence_key(q_b1, SM121, cfg_r2) == _tuning._equivalence_key(
        q_b1, SM121, cfg_r4
    )
    # B>1 verify never sets laguna_verify_two_wave_b1, so r=1 and r=2 collapse.
    assert _tuning._equivalence_key(q_b4, SM121, cfg_r1) == _tuning._equivalence_key(
        q_b4, SM121, cfg_r2
    )
    # Same for architecture_max_chunks_per_request differences.
    cfg_arch = replace(
        cfg_r2,
        architecture_max_chunks_per_request=cfg_r2.architecture_max_chunks_per_request
        * 2,
    )
    assert _execution_fields(cfg_r2) == _execution_fields(cfg_arch)
    assert _tuning._equivalence_key(q_b1, SM121, cfg_r2) == _tuning._equivalence_key(
        q_b1, SM121, cfg_arch
    )


@pytest.mark.cpu_only
def test_paged_equivalence_key_collapses_unsplit_extend_to_two_candidates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_cuda_device(monkeypatch, SM121)
    q = _query(
        mode="extend",
        kv_dtype="float8_e4m3fn",
        batch_size=1,
        query_len=4096,
        cache_tokens=16384,
        force_split_kv=False,
        requested_max_partial_rows=0,
    )
    raw_default = list(_tuning.TUNING.parameter_space(q, SM121).configurations())
    dedup_default = [cfg for _, cfg in _tuning.TUNING.choices(q, SM121)]
    dedup_audit = [
        cfg
        for _, cfg in _tuning.TUNING.choices(replace(q, autotune_effort="audit"), SM121)
    ]
    assert len(raw_default) >= 12
    assert len(dedup_default) == 2
    assert len(dedup_audit) == 2
    assert {cfg.extend_fp8_pv_repack for cfg in dedup_default} == {False, True}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_paged_equivalence_key_session_decode_reduces_candidates_and_matches_ref(
    tmp_path,
) -> None:
    require_b12x()
    device = torch.device("cuda", 0)
    detected = detect_device(device)
    if detected.identity.compute_capability[0] < 12:
        pytest.skip("SM12x required")

    batch, q_heads, kv_heads, head_dim, page_size = 4, 16, 2, 256, 64
    pages_per_req = 64
    total_pages = batch * pages_per_req
    gen = torch.Generator(device=device).manual_seed(42)
    q = torch.randn(
        (batch, q_heads, head_dim),
        dtype=torch.bfloat16,
        device=device,
        generator=gen,
    )
    k_cache = (
        torch.randn(
            (total_pages, page_size, kv_heads, head_dim),
            dtype=torch.bfloat16,
            device=device,
            generator=gen,
        )
        * 0.25
    ).to(torch.float8_e4m3fn)
    v_cache = (
        torch.randn(
            (total_pages, page_size, kv_heads, head_dim),
            dtype=torch.bfloat16,
            device=device,
            generator=gen,
        )
        * 0.25
    ).to(torch.float8_e4m3fn)
    table = torch.arange(total_pages, dtype=torch.int32, device=device).view(
        batch, pages_per_req
    )
    lengths = torch.full(
        (batch,), pages_per_req * page_size, dtype=torch.int32, device=device
    )
    cu_q = torch.arange(0, batch + 1, dtype=torch.int32, device=device)
    out = torch.empty_like(q)
    descale = torch.ones((batch,), dtype=torch.float32, device=device)

    caps = paged.Caps(
        device=device,
        mode="decode",
        dtype=torch.bfloat16,
        kv_dtype=torch.float8_e4m3fn,
        num_q_heads=q_heads,
        num_kv_heads=kv_heads,
        head_dim_qk=head_dim,
        head_dim_vo=head_dim,
        page_size=page_size,
        max_total_q=batch,
        max_batch=batch,
        max_page_table_width=pages_per_req,
        max_work_items=0,
        max_partial_rows=0,
        num_cache_pages=total_pages,
        use_cuda_graph=True,
    )
    args = dict(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        output=out,
        page_table=table,
        cache_seqlens=lengths,
        cu_seqlens_q=cu_q,
        k_descale=descale,
        v_descale=descale,
    )
    decode_plan = paged.plan(
        caps, invocation=paged.invocation_from_tensors(caps, **args)
    )
    raw_count = sum(
        1
        for _ in _tuning.TUNING.parameter_space(
            decode_plan.query, detected.identity
        ).configurations()
    )
    eligible = _tuning.TUNING.eligible_plan(decode_plan.query, detected.identity)
    assert len(eligible.candidates) < raw_count

    q_seed = q.clone()
    with PreparationSession(
        device=device,
        autotune=True,
        cache_dir=str(tmp_path / "cache"),
        compile_workers=0,
        rounds=1,
        samples=2,
    ) as session:

        def prepare_call(state):
            scratch = [
                torch.empty(s.shape, dtype=s.dtype, device=device)
                for s in state.scratch_plan.scratch_specs()
            ]
            binding = state.bind(scratch=scratch, **args, window_left=-1)
            return PreparedCall(
                run=lambda: state.run(binding),
                output=out,
                produce=lambda: (out.fill_(float("nan")), q.copy_(q_seed)),
                owners=(scratch, binding),
            )

        session.prepare(
            (
                decode_plan.request(
                    name="paged.eq.decode",
                    prepare_call=prepare_call,
                    benchmark_call=prepare_call,
                ),
            )
        )
        session.freeze()
        spec = decode_plan.scratch_specs()[0]
        scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            binding = paged.bind(decode_plan, scratch=scratch, **args, window_left=-1)
            paged.run(plan=decode_plan, binding=binding)
        torch.cuda.synchronize()
        out.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()

    ref, _ = paged_attention_reference(
        q,
        k_cache.float(),
        v_cache.float(),
        table,
        lengths,
        cu_q,
        causal=True,
    )
    torch.testing.assert_close(out.float(), ref.float(), atol=5e-2, rtol=5e-2)
