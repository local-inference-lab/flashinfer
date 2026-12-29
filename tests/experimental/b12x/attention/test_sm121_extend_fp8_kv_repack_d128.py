# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract, traits, and kernel-policy tests for SM121 extend_fp8_kv_repack_d128."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import cutlass
import pytest
import torch

from b12x.attention.paged import _tuning, forward_extend_generic, traits
from b12x.preparation.device import DeviceIdentity
from b12x.preparation.tuning import AutotuneEffort, FrozenMapping, ParameterBinding

SM121_40 = DeviceIdentity("nvidia", (12, 1), 40, "NVIDIA GB10 40SM")
SM121_48 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10 48SM")
SM121_32_GC = DeviceIdentity("nvidia", (12, 1), 32, "NVIDIA GB10 32SM GreenCtx")
SM120_170 = DeviceIdentity("nvidia", (12, 0), 170, "RTX 5090 170SM")
SM103_148 = DeviceIdentity("nvidia", (10, 3), 148, "SM103 148SM")


def _mock_cuda_device(
    monkeypatch: pytest.MonkeyPatch,
    device: DeviceIdentity | None,
) -> None:
    capability = (12, 0) if device is None else device.compute_capability
    sm_count = 188 if device is None else device.sm_count
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev: SimpleNamespace(
            major=capability[0],
            minor=capability[1],
            multi_processor_count=sm_count,
            shared_memory_per_multiprocessor=102400,
            shared_memory_per_block_optin=101376,
        ),
    )
    monkeypatch.setattr(
        torch.cuda,
        "get_device_capability",
        lambda _dev: capability,
    )


def _extend_d128_query(
    *,
    q_heads: int = 16,
    kv_heads: int = 1,
    batch_size: int = 1,
    window_left: int = -1,
    query_len: int = 4096,
    cache_tokens: int = 32768,
    autotune_effort: AutotuneEffort = AutotuneEffort.DEFAULT,
    abi: dict | None = None,
) -> _tuning.GqaQuery:
    return _tuning.GqaQuery(
        device="cuda:0",
        mode="extend",
        q_dtype="bfloat16",
        kv_dtype="float8_e4m3fn",
        kv_cache_layout="separate",
        q_heads=q_heads,
        kv_heads=kv_heads,
        head_dim_qk=128,
        head_dim_vo=128,
        page_size=128,
        batch_size=batch_size,
        query_len=query_len,
        cache_tokens=cache_tokens,
        window_left=window_left,
        use_cuda_graph=True,
        requested_graph_ctas_per_sm=None,
        requested_max_work_items=None,
        requested_max_partial_rows=None,
        force_split_kv=None,
        controls=FrozenMapping(),
        autotune_effort=autotune_effort,
        abi=FrozenMapping() if abi is None else FrozenMapping(abi),
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize("device", [SM121_48, SM121_40, SM121_32_GC])
def test_extend_fp8_kv_repack_d128_knob_schema_and_sm121_racing(
    monkeypatch: pytest.MonkeyPatch,
    device: DeviceIdentity,
) -> None:
    _mock_cuda_device(monkeypatch, device)
    knobs = {k.name: k for k in _tuning.TUNING.knobs}
    assert "extend_fp8_kv_repack_d128" in knobs
    assert knobs["extend_fp8_kv_repack_d128"].binding is ParameterBinding.COMPILE
    assert _tuning.TUNING.config_schema_version == 24
    assert _tuning.TUNING.candidate_contract_version == 11

    for wl in (-1, 2047):
        q = _extend_d128_query(window_left=wl)
        default_cfg = _tuning.TUNING.default_config(q, device)
        assert default_cfg.extend_fp8_kv_repack_d128 is False
        choices = [cfg for _, cfg in _tuning.TUNING.choices(q, device)]
        assert default_cfg in choices
        assert {cfg.extend_fp8_kv_repack_d128 for cfg in choices} == {False, True}

        q_off = replace(q, autotune_effort=AutotuneEffort.OFF)
        off_choices = [cfg for _, cfg in _tuning.TUNING.choices(q_off, device)]
        assert off_choices == [default_cfg]


@pytest.mark.cpu_only
def test_extend_fp8_kv_repack_d128_preserves_laguna_default_and_non_sm121(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_cuda_device(monkeypatch, SM121_48)
    q_laguna = _extend_d128_query(q_heads=36, kv_heads=4, window_left=511)
    assert (
        _tuning.TUNING.default_config(q_laguna, SM121_48).extend_fp8_kv_repack_d128
        is True
    )
    assert {
        cfg.extend_fp8_kv_repack_d128
        for _, cfg in _tuning.TUNING.choices(q_laguna, SM121_48)
    } == {False, True}

    q_muse = _extend_d128_query(q_heads=16, kv_heads=1, window_left=-1)
    for dev in (SM120_170, SM103_148, None):
        _mock_cuda_device(monkeypatch, dev)
        q_dev = (
            q_muse
            if dev is not None
            else replace(q_muse, requested_graph_ctas_per_sm=1)
        )
        default_cfg = _tuning.TUNING.default_config(q_dev, dev)
        assert default_cfg.extend_fp8_kv_repack_d128 is None
        choices = [cfg for _, cfg in _tuning.TUNING.choices(q_dev, dev)]
        assert default_cfg in choices
        assert {cfg.extend_fp8_kv_repack_d128 for cfg in choices} == {None}


@pytest.mark.cpu_only
def test_extend_fp8_kv_repack_d128_rejects_ineligible_abi_and_non_sm121_validate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_cuda_device(monkeypatch, SM121_48)
    q_sink = _extend_d128_query(abi={"attention_sink_bias": "float32"})
    assert (
        _tuning.TUNING.default_config(q_sink, SM121_48).extend_fp8_kv_repack_d128
        is None
    )
    assert {
        cfg.extend_fp8_kv_repack_d128
        for _, cfg in _tuning.TUNING.choices(q_sink, SM121_48)
    } == {None}

    _mock_cuda_device(monkeypatch, SM120_170)
    q_muse = _extend_d128_query()
    cfg_sm120 = _tuning.TUNING.default_config(q_muse, SM120_170)
    with pytest.raises(ValueError, match="extend_fp8_kv_repack_d128"):
        _tuning.TUNING.validate_config(
            q_muse, replace(cfg_sm120, extend_fp8_kv_repack_d128=True), SM120_170
        )

    # Laguna GQA6 full-attention prefill (24Q/4KV, 1 <= batch <= 8, window_left < 0)
    # overrides cta_tile_q to 64 in planner.py, so extend_fp8_kv_repack_d128 is ineligible.
    _mock_cuda_device(monkeypatch, SM121_48)
    for batch_size in (1, 8):
        q_laguna_gqa6 = _extend_d128_query(
            q_heads=24, kv_heads=4, batch_size=batch_size, window_left=-1
        )
        cfg_gqa6 = _tuning.TUNING.default_config(q_laguna_gqa6, SM121_48)
        assert cfg_gqa6.extend_fp8_kv_repack_d128 is None
        assert {
            cfg.extend_fp8_kv_repack_d128
            for _, cfg in _tuning.TUNING.choices(q_laguna_gqa6, SM121_48)
        } == {None}
        with pytest.raises(ValueError, match="extend_fp8_kv_repack_d128"):
            _tuning.TUNING.validate_config(
                q_laguna_gqa6,
                replace(cfg_gqa6, extend_fp8_kv_repack_d128=True),
                SM121_48,
            )

    # Outside that override (SWA window_left >= 0 or batch > 8), 24Q/4KV remains eligible.
    for q_elig in (
        _extend_d128_query(q_heads=24, kv_heads=4, batch_size=1, window_left=511),
        _extend_d128_query(q_heads=24, kv_heads=4, batch_size=9, window_left=-1),
    ):
        assert {
            cfg.extend_fp8_kv_repack_d128
            for _, cfg in _tuning.TUNING.choices(q_elig, SM121_48)
        } == {False, True}

    # GqaConfig.from_config preserves legacy omission as None and rejects non-bool values.
    base_dict = dict(_tuning.TUNING.config_payload(cfg_gqa6))
    base_dict.pop("extend_fp8_kv_repack_d128")
    assert (
        _tuning.GqaConfig.from_config(
            FrozenMapping(base_dict)
        ).extend_fp8_kv_repack_d128
        is None
    )
    with pytest.raises(TypeError, match="extend_fp8_kv_repack_d128"):
        _tuning.GqaConfig.from_config(
            FrozenMapping({**base_dict, "extend_fp8_kv_repack_d128": 1})
        )


@pytest.mark.cpu_only
def test_traits_and_extend_kernel_switch_n32_repack_and_differ_in_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_cuda_device(monkeypatch, SM121_48)
    plan = SimpleNamespace(
        mode="extend",
        device=torch.device("cpu"),
        enable_cuda_graph=True,
        msa_block_sparse=False,
        window_left=2047,
        page_size=128,
        cta_tile_q=128,
        head_dim_qk=128,
        head_dim_vo=128,
        num_q_heads=16,
        num_kv_heads=1,
        gqa_group_size=16,
        dtype=torch.bfloat16,
        kv_dtype=torch.float8_e4m3fn,
        split_kv=False,
        graph_ctas_per_sm=2,
        fixed_split_size=-1,
        graph_chunk_policy=False,
    )
    t_false = traits.select_paged_forward_traits_from_plan(
        plan, extend_fp8_kv_repack_d128=False
    )
    t_true = traits.select_paged_forward_traits_from_plan(
        plan, extend_fp8_kv_repack_d128=True
    )
    assert t_false.cta_tile_kv == 64
    assert t_true.cta_tile_kv == 32
    assert t_true.num_mma_kv == 2
    assert t_true.num_ctas_per_sm == 2

    k_false = forward_extend_generic.build_extend_forward_kernel(
        t_false,
        False,
        False,
        window_left=2047,
        page_size=128,
        use_fp8_kv_repack_bf16=False,
    )
    k_true = forward_extend_generic.build_extend_forward_kernel(
        t_true,
        False,
        False,
        window_left=2047,
        page_size=128,
        use_fp8_kv_repack_bf16=True,
    )
    assert k_false.use_kv_repack_bf16 is False
    assert k_true.use_kv_repack_bf16 is True
    assert k_true.use_kv_repack is True
    assert k_false.dtype_q == cutlass.BFloat16
    assert (t_false, bool(getattr(k_false, "use_kv_repack_bf16", False))) != (
        t_true,
        bool(getattr(k_true, "use_kv_repack_bf16", False)),
    )


def _run_d128_extend_cuda_graph_parity(
    *,
    device: torch.device,
    window_left: int,
    override_value: bool,
):
    from b12x._lib.compile_plan import program_keys
    from b12x.attention import paged
    from b12x.preparation import (
        PreparationSession,
        PreparedCall,
        detect_device,
        require_prepared,
    )
    from b12x.attention.paged.reference import paged_attention_reference

    q_heads, kv_heads = 16, 1
    head_dim = 128
    page_size = 128
    batch_size = 1
    max_total_q = 256
    max_pages = 32
    pool_pages = 36

    torch.manual_seed(2026 + (0 if window_left < 0 else 1))
    q = (
        torch.randn(
            (max_total_q, q_heads, head_dim), dtype=torch.bfloat16, device=device
        )
        * 0.25
    )
    k_bf16 = (
        torch.randn(
            (pool_pages, page_size, kv_heads, head_dim),
            dtype=torch.bfloat16,
            device=device,
        )
        * 0.25
    )
    v_bf16 = (
        torch.randn(
            (pool_pages, page_size, kv_heads, head_dim),
            dtype=torch.bfloat16,
            device=device,
        )
        * 0.25
    )
    k_cache = k_bf16.to(torch.float8_e4m3fn)
    v_cache = v_bf16.to(torch.float8_e4m3fn)
    k_descale = torch.tensor([0.37], dtype=torch.float32, device=device)
    v_descale = torch.tensor([0.61], dtype=torch.float32, device=device)

    table = torch.arange(max_pages, dtype=torch.int32, device=device).unsqueeze(0)
    lengths = torch.tensor([2560], dtype=torch.int32, device=device)
    cu = torch.tensor([0, max_total_q], dtype=torch.int32, device=device)
    out = torch.full(
        (max_total_q, q_heads, head_dim),
        float("nan"),
        dtype=torch.bfloat16,
        device=device,
    )
    caps = paged.Caps(
        device=device,
        mode="extend",
        dtype=torch.bfloat16,
        kv_dtype=torch.float8_e4m3fn,
        num_q_heads=q_heads,
        num_kv_heads=kv_heads,
        head_dim_qk=head_dim,
        head_dim_vo=head_dim,
        page_size=page_size,
        max_total_q=max_total_q,
        max_batch=batch_size,
        max_page_table_width=max_pages,
        num_cache_pages=pool_pages,
        max_work_items=128,
        max_partial_rows=0,
        use_cuda_graph=True,
        copy_runtime_metadata=False,
    )
    args = dict(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=table,
        cache_seqlens=lengths,
        cu_seqlens_q=cu,
        output=out,
        k_descale=k_descale,
        v_descale=v_descale,
    )
    inv = dict(
        paged.invocation_from_tensors(caps, **args),
        window_left=window_left,
        query_len=max_total_q,
        graph_ctas_per_sm=2,
    )
    base_plan = paged.plan(caps, invocation=inv)
    detected = detect_device(device)
    override_cfg = replace(
        _tuning.TUNING.default_config(base_plan.query, detected.identity),
        extend_fp8_kv_repack_d128=override_value,
    )
    plan = paged.plan(caps, invocation=inv, override=override_cfg)

    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:

        def prepare(state):
            scratch = [
                torch.empty(s.shape, dtype=s.dtype, device=device)
                for s in state.scratch_plan.scratch_specs()
            ]
            binding = state.bind(scratch=scratch, **args, window_left=window_left)
            return PreparedCall(
                run=lambda: state.run(binding),
                owners=(scratch, binding),
            )

        session.prepare(
            (
                plan.request(
                    name=f"extend.d128_repack.{window_left}.{override_value}",
                    prepare_call=prepare,
                ),
            )
        )
        state = require_prepared(plan, "attention.gqa", device)
        assert state.config.extend_fp8_kv_repack_d128 is override_value
        launcher = next(iter(state.programs.values()))
        assert launcher.traits.cta_tile_kv == (32 if override_value else 64)
        assert launcher.forward_kernel.use_kv_repack_bf16 is override_value

        session.freeze()
        (spec,) = plan.scratch_specs()
        shared_scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
        warmup_binding = paged.bind(
            plan, scratch=shared_scratch, **args, window_left=window_left
        )
        out.fill_(float("nan"))
        paged.run(binding=warmup_binding)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph):
                binding = paged.bind(
                    plan, scratch=shared_scratch, **args, window_left=window_left
                )
                paged.run(binding=binding)
            torch.cuda.synchronize()

            ref_k = k_cache.float() * k_descale.view(1, 1, kv_heads, 1)
            ref_v = v_cache.float() * v_descale.view(1, 1, kv_heads, 1)

            for live_q, live_kv in ((256, 2560), (128, 768), (64, 256)):
                cu.copy_(torch.tensor([0, live_q], dtype=torch.int32, device=device))
                lengths.copy_(torch.tensor([live_kv], dtype=torch.int32, device=device))
                out.fill_(float("nan"))
                shared_scratch.fill_(0x5A)
                graph.replay()
                torch.cuda.synchronize()

                assert torch.isfinite(out[:live_q]).all()
                ref_out = paged_attention_reference(
                    q[:live_q],
                    ref_k,
                    ref_v,
                    table,
                    lengths,
                    cu,
                    causal=True,
                    window_left=window_left,
                )[0]
                max_diff = (out[:live_q].float() - ref_out.float()).abs().max().item()
                assert max_diff <= 5e-3, (
                    f"extend_fp8_kv_repack_d128={override_value} wl={window_left} "
                    f"live=({live_q}, {live_kv}) max_diff={max_diff}"
                )
        finally:
            graph.reset()
        return program_keys(launcher.forward)


@pytest.mark.parametrize("window_left", [-1, 2047])
def test_cuda_sm121_extend_fp8_kv_repack_d128_parity_and_cuda_graph(
    window_left: int,
) -> None:
    from tests.experimental.b12x.conftest import require_b12x

    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    if torch.cuda.get_device_capability(device) != (12, 1):
        pytest.skip("SM121-only extend_fp8_kv_repack_d128")
    key_false = _run_d128_extend_cuda_graph_parity(
        device=device, window_left=window_left, override_value=False
    )
    key_true = _run_d128_extend_cuda_graph_parity(
        device=device, window_left=window_left, override_value=True
    )
    assert key_false != key_true


@pytest.mark.parametrize("window_left", [-1, 2047])
def test_cuda_sm121_extend_fp8_kv_repack_d128_autotune_session(
    tmp_path,
    window_left: int,
) -> None:
    from b12x.attention import paged
    from b12x.preparation import (
        PreparationSession,
        PreparedCall,
        detect_device,
        require_prepared,
    )
    from b12x.attention.paged.reference import paged_attention_reference
    from tests.experimental.b12x.conftest import require_b12x

    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    if torch.cuda.get_device_capability(device) != (12, 1):
        pytest.skip("SM121-only extend_fp8_kv_repack_d128")

    q_heads, kv_heads = 16, 1
    head_dim = 128
    page_size = 128
    batch_size = 1
    max_total_q = 256
    max_pages = 32
    pool_pages = 36

    torch.manual_seed(2027)
    q = (
        torch.randn(
            (max_total_q, q_heads, head_dim), dtype=torch.bfloat16, device=device
        )
        * 0.25
    )
    k_cache = (
        torch.randn(
            (pool_pages, page_size, kv_heads, head_dim),
            dtype=torch.bfloat16,
            device=device,
        )
        * 0.25
    ).to(torch.float8_e4m3fn)
    v_cache = (
        torch.randn(
            (pool_pages, page_size, kv_heads, head_dim),
            dtype=torch.bfloat16,
            device=device,
        )
        * 0.25
    ).to(torch.float8_e4m3fn)
    k_descale = torch.tensor([0.45], dtype=torch.float32, device=device)
    v_descale = torch.tensor([0.55], dtype=torch.float32, device=device)

    table = torch.arange(max_pages, dtype=torch.int32, device=device).unsqueeze(0)
    lengths = torch.tensor([2560], dtype=torch.int32, device=device)
    cu = torch.tensor([0, max_total_q], dtype=torch.int32, device=device)
    out = torch.full(
        (max_total_q, q_heads, head_dim),
        float("nan"),
        dtype=torch.bfloat16,
        device=device,
    )
    caps = paged.Caps(
        device=device,
        mode="extend",
        dtype=torch.bfloat16,
        kv_dtype=torch.float8_e4m3fn,
        num_q_heads=q_heads,
        num_kv_heads=kv_heads,
        head_dim_qk=head_dim,
        head_dim_vo=head_dim,
        page_size=page_size,
        max_total_q=max_total_q,
        max_batch=batch_size,
        max_page_table_width=max_pages,
        num_cache_pages=pool_pages,
        max_work_items=128,
        max_partial_rows=0,
        use_cuda_graph=True,
        copy_runtime_metadata=False,
    )
    args = dict(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=table,
        cache_seqlens=lengths,
        cu_seqlens_q=cu,
        output=out,
        k_descale=k_descale,
        v_descale=v_descale,
    )
    inv = dict(
        paged.invocation_from_tensors(caps, **args),
        window_left=window_left,
        query_len=max_total_q,
        graph_ctas_per_sm=2,
    )
    plan = paged.plan(caps, invocation=inv)
    detected = detect_device(device)
    choices = [cfg for _, cfg in _tuning.TUNING.choices(plan.query, detected.identity)]
    assert {cfg.extend_fp8_kv_repack_d128 for cfg in choices} == {False, True}

    seen_values: set[bool] = set()
    with PreparationSession(
        device=device, autotune=True, compile_workers=0, cache_dir=tmp_path
    ) as session:

        def prepare(state):
            seen_values.add(state.config.extend_fp8_kv_repack_d128)
            scratch = [
                torch.empty(s.shape, dtype=s.dtype, device=device)
                for s in state.scratch_plan.scratch_specs()
            ]
            q_tmp = q.clone()
            out_tmp = torch.empty_like(out)
            local_args = dict(args, q=q_tmp, output=out_tmp)
            binding = state.bind(scratch=scratch, **local_args, window_left=window_left)
            return PreparedCall(
                run=lambda b=binding: state.run(b),
                output=out_tmp,
                produce=lambda dst=q_tmp: dst.copy_(q),
                owners=(q_tmp, out_tmp, binding, *scratch),
            )

        session.prepare(
            (
                plan.request(
                    name=f"extend.autotune.d128_repack.{window_left}",
                    prepare_call=prepare,
                    benchmark_call=prepare,
                ),
            )
        )
        assert seen_values == {False, True}
        state = require_prepared(plan, "attention.gqa", device)
        assert isinstance(state.config.extend_fp8_kv_repack_d128, bool)

        spec = plan.scratch_specs()[0]
        shared_scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
        binding = paged.bind(
            plan, scratch=[shared_scratch], **args, window_left=window_left
        )
        out.fill_(float("nan"))
        paged.run(binding=binding)
        torch.cuda.synchronize()

        ref_k = k_cache.float() * k_descale.view(1, 1, kv_heads, 1)
        ref_v = v_cache.float() * v_descale.view(1, 1, kv_heads, 1)
        ref_out = paged_attention_reference(
            q,
            ref_k,
            ref_v,
            table,
            lengths,
            cu,
            causal=True,
            window_left=window_left,
        )[0]
        max_diff = (out.float() - ref_out.float()).abs().max().item()
        assert max_diff <= 5e-3
