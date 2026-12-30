"""CPU contract and CUDA-graph tests for runtime-bound decode graph residencies."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from b12x.attention import paged
from b12x.attention.paged import _preparation, _tuning
from b12x.attention.paged.reference import paged_attention_reference
from b12x.preparation import (
    DetectedDevice,
    DeviceIdentity,
    FrozenMapping,
    ParameterBinding,
    PreparationSession,
    PreparedCall,
    detect_device,
    require_prepared,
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
            kv_dtype="bfloat16",
            q_heads=16,
            kv_heads=2,
            head_dim_qk=128,
            head_dim_vo=128,
            page_size=64,
            kv_cache_layout="separate",
            batch_size=4,
            query_len=1,
            cache_tokens=16384,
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


def _plan_for_decode(
    *,
    batch: int = 4,
    q_heads: int = 16,
    kv_heads: int = 2,
    head_dim: int = 256,
    page_size: int = 64,
    num_pages: int = 256,
    kv_dtype: torch.dtype = torch.bfloat16,
    window_left: int = -1,
):
    caps = paged.Caps(
        device="cuda:0",
        mode="decode",
        dtype=torch.bfloat16,
        kv_dtype=kv_dtype,
        num_q_heads=q_heads,
        num_kv_heads=kv_heads,
        head_dim_qk=head_dim,
        head_dim_vo=head_dim,
        page_size=page_size,
        max_total_q=batch,
        max_batch=batch,
        max_page_table_width=num_pages,
        max_work_items=0,
        max_partial_rows=0,
        num_cache_pages=num_pages,
        use_cuda_graph=True,
    )
    q_desc = {
        "shape": (batch, q_heads, head_dim),
        "strides": (q_heads * head_dim, head_dim, 1),
        "dtype": "bfloat16",
        "alignment": 16,
    }
    kv_name = str(kv_dtype).removeprefix("torch.")
    kv_desc = {
        "shape": (num_pages, page_size, kv_heads, head_dim),
        "strides": (
            page_size * kv_heads * head_dim,
            kv_heads * head_dim,
            head_dim,
            1,
        ),
        "dtype": kv_name,
        "alignment": 16,
    }
    operands = {
        "q": q_desc,
        "k_cache": kv_desc,
        "v_cache": kv_desc,
        "output": q_desc,
        "page_table": {
            "shape": (batch, num_pages),
            "strides": (num_pages, 1),
            "dtype": "int32",
            "alignment": 16,
        },
        "cache_seqlens": {
            "shape": (batch,),
            "strides": (1,),
            "dtype": "int32",
            "alignment": 16,
        },
        "cu_seqlens_q": {
            "shape": (batch + 1,),
            "strides": (1,),
            "dtype": "int32",
            "alignment": 16,
        },
    }
    invocation = FrozenMapping(
        {
            **dict(paged.invocation_from_descriptors(caps, operands=operands)),
            "window_left": window_left,
        }
    )
    return paged.plan(caps, invocation=invocation)


@pytest.mark.cpu_only
@pytest.mark.parametrize("device", ALL_DEVICES)
@pytest.mark.parametrize("batch_size", [1, 4])
@pytest.mark.parametrize("kv_dtype", ["bfloat16", "float8_e4m3fn"])
@pytest.mark.parametrize("window_left", [-1, 511])
def test_regular_decode_graph_binds_residency_and_policy_at_runtime(
    monkeypatch: pytest.MonkeyPatch,
    device: DeviceIdentity,
    batch_size: int,
    kv_dtype: str,
    window_left: int,
) -> None:
    _mock_cuda_device(monkeypatch, device)
    query = _query(batch_size=batch_size, kv_dtype=kv_dtype, window_left=window_left)
    space = _tuning.TUNING.parameter_space(query, device)
    bindings = {knob.name: knob.binding for knob in space.knobs}
    assert bindings["graph_ctas_per_sm"] is ParameterBinding.RUNTIME
    assert bindings["apply_chunk_efficiency_policy"] is ParameterBinding.RUNTIME
    assert bindings["force_split_kv"] is ParameterBinding.COMPILE

    # Every assignment with the same force_split_kv shares one compile assignment.
    compile_assignments = {space.compile_assignment(p) for p in space.configurations()}
    assert len(compile_assignments) == 2

    # effort="off" preserves the default singleton.
    off_query = replace(query, autotune_effort="off")
    default_cfg = _tuning.TUNING.default_config(query, device)
    assert _tuning.TUNING.configure(off_query, device=device).default == default_cfg
    off_choices = [cfg for _, cfg in _tuning.TUNING.choices(off_query, device)]
    assert off_choices == [default_cfg]


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "overrides",
    [
        # Laguna analytic decode bakes total_num_partial_rows into the kernel.
        dict(
            kv_dtype="float8_e4m3fn",
            q_heads=24,
            kv_heads=4,
            head_dim_qk=128,
            head_dim_vo=128,
            page_size=128,
            batch_size=4,
            window_left=-1,
        ),
        # Multi-qtile decode uses BLOCK_WORK_ITEMS = next_pow2(work_capacity).
        dict(q_heads=32, kv_heads=1),
        # MSA block-sparse decode compiles BLOCK_WORK_ITEMS per work capacity.
        dict(abi=FrozenMapping({"q2k_indices": {"shape": (2, 4, 16)}})),
        # Turbo FP8 MMA flags depend on plan.kv_chunk_size.
        dict(
            kv_dtype="float8_e4m3fn",
            controls=FrozenMapping({"B12X_TURBO_ATTN": "1"}),
        ),
        # Non-graph decode, extend, and verify keep compile-bound knobs.
        dict(use_cuda_graph=False),
        dict(mode="extend", query_len=512),
        dict(mode="verify", query_len=4),
    ],
)
def test_non_regular_queries_keep_compile_bound_residency(
    monkeypatch: pytest.MonkeyPatch,
    overrides: dict[str, object],
) -> None:
    _mock_cuda_device(monkeypatch, SM121)
    query = _query(**overrides)
    space = _tuning.TUNING.parameter_space(query, SM121)
    bindings = {knob.name: knob.binding for knob in space.knobs}
    assert bindings["graph_ctas_per_sm"] is ParameterBinding.COMPILE
    assert bindings["apply_chunk_efficiency_policy"] is ParameterBinding.COMPILE


@pytest.mark.cpu_only
@pytest.mark.parametrize("device", ALL_DEVICES)
def test_regular_decode_compile_jobs_deduplicate_across_residencies(
    monkeypatch: pytest.MonkeyPatch,
    device: DeviceIdentity,
) -> None:
    _mock_cuda_device(monkeypatch, device)
    detected = DetectedDevice(0, device)
    regular_plan = _plan_for_decode(batch=4, q_heads=16, kv_heads=2, head_dim=128)
    split_jobs = set()
    direct_jobs = set()
    split_configs = 0

    def _job_sig(jobs):
        return tuple(
            (job.factory, job.args[0], job.args[1], job.args[2]) for job in jobs
        )

    for assignment, cfg in _tuning.TUNING.choices(
        replace(regular_plan.query, autotune_effort="audit"), device
    ):
        sig = _job_sig(regular_plan._compile_jobs(cfg, detected))
        if assignment["force_split_kv"]:
            split_configs += 1
            split_jobs.add(sig)
        else:
            direct_jobs.add(sig)
    assert split_configs > 4
    assert len(split_jobs) == 1
    assert len(direct_jobs) == 1
    assert split_jobs != direct_jobs

    # Laguna analytic decode keeps distinct compile jobs across partial capacities.
    laguna_plan = _plan_for_decode(
        batch=4,
        q_heads=24,
        kv_heads=4,
        head_dim=128,
        page_size=128,
        num_pages=64,
        kv_dtype=torch.float8_e4m3fn,
        window_left=-1,
    )
    laguna_split_jobs = {
        _job_sig(laguna_plan._compile_jobs(cfg, detected))
        for assignment, cfg in _tuning.TUNING.choices(laguna_plan.query, device)
        if assignment["force_split_kv"]
    }
    assert len(laguna_split_jobs) > 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("batch_size", [1, 4])
@pytest.mark.parametrize("kv_dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_regular_decode_autotune_shares_compiled_programs_and_matches_reference(
    monkeypatch: pytest.MonkeyPatch,
    batch_size: int,
    kv_dtype: torch.dtype,
    tmp_path,
) -> None:
    require_b12x()
    device = torch.device("cuda", 0)
    detected = detect_device(device)
    if detected.identity.compute_capability[0] < 12:
        pytest.skip("SM12x required")

    q_heads, kv_heads, head_dim, page_size = 16, 2, 128, 64
    pages_per_req = 32
    total_pages = batch_size * pages_per_req
    gen = torch.Generator(device=device).manual_seed(17 + batch_size)
    q = torch.randn(
        (batch_size, q_heads, head_dim),
        dtype=torch.bfloat16,
        device=device,
        generator=gen,
    )
    k_bf16 = (
        torch.randn(
            (total_pages, page_size, kv_heads, head_dim),
            dtype=torch.bfloat16,
            device=device,
            generator=gen,
        )
        * 0.25
    )
    v_bf16 = (
        torch.randn(
            (total_pages, page_size, kv_heads, head_dim),
            dtype=torch.bfloat16,
            device=device,
            generator=gen,
        )
        * 0.25
    )
    k_cache = k_bf16.to(kv_dtype)
    v_cache = v_bf16.to(kv_dtype)
    table = torch.arange(total_pages, dtype=torch.int32, device=device).view(
        batch_size, pages_per_req
    )
    lengths = torch.full(
        (batch_size,), pages_per_req * page_size, dtype=torch.int32, device=device
    )
    cu_q = torch.arange(0, batch_size + 1, dtype=torch.int32, device=device)
    out = torch.empty_like(q)
    descale = (
        torch.ones((batch_size,), dtype=torch.float32, device=device)
        if kv_dtype == torch.float8_e4m3fn
        else None
    )

    caps = paged.Caps(
        device=device,
        mode="decode",
        dtype=torch.bfloat16,
        kv_dtype=kv_dtype,
        num_q_heads=q_heads,
        num_kv_heads=kv_heads,
        head_dim_qk=head_dim,
        head_dim_vo=head_dim,
        page_size=page_size,
        max_total_q=batch_size,
        max_batch=batch_size,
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
    invocation = paged.invocation_from_tensors(caps, **args)
    decode_plan = paged.plan(caps, invocation=invocation)

    compile_payloads: set[object] = set()
    orig_compile_paged = _preparation.compile_paged

    def counting_compile_paged(
        caps_payload, config_payload, inv, ordinal, identity_payload
    ):
        compile_payloads.add(config_payload)
        return orig_compile_paged(
            caps_payload, config_payload, inv, ordinal, identity_payload
        )

    monkeypatch.setattr(_preparation, "compile_paged", counting_compile_paged)

    q_seed = q.clone()

    with PreparationSession(
        device=device,
        autotune=True,
        cache_dir=str(tmp_path / "cache"),
        compile_workers=0,
        rounds=2,
        samples=3,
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
                    name="regular.decode",
                    prepare_call=prepare_call,
                    benchmark_call=prepare_call,
                ),
            )
        )
        # Only two distinct compile configs: force_split_kv=False and True.
        assert 1 <= len(compile_payloads) <= 2

        state = require_prepared(decode_plan, "attention.gqa", device)
        session.freeze()
        spec = decode_plan.scratch_specs()[0]
        scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            binding = paged.bind(decode_plan, scratch=scratch, **args, window_left=-1)
            paged.run(plan=decode_plan, binding=binding)
        torch.cuda.synchronize()

        ref_k = k_cache.float() if kv_dtype == torch.float8_e4m3fn else k_cache
        ref_v = v_cache.float() if kv_dtype == torch.float8_e4m3fn else v_cache
        test_lengths = (
            [pages_per_req * page_size] * batch_size,
            [min(377, pages_per_req * page_size)]
            + ([0, min(193, pages_per_req * page_size), 0] if batch_size == 4 else []),
        )
        for live in test_lengths:
            lengths.copy_(torch.tensor(live, dtype=torch.int32, device=device))
            out.fill_(float("nan"))
            scratch.fill_(0x5A)
            graph.replay()
            torch.cuda.synchronize()
            for row, seqlen in enumerate(live):
                if seqlen == 0:
                    continue
                assert torch.isfinite(out[row]).all()
                ref_out = paged_attention_reference(
                    q[row : row + 1],
                    ref_k,
                    ref_v,
                    table[row : row + 1],
                    lengths[row : row + 1],
                    torch.tensor([0, 1], dtype=torch.int32, device=device),
                    causal=True,
                    window_left=-1,
                )[0]
                diff = (out[row].float() - ref_out[0].float()).abs().max().item()
                tol = 5e-3 if kv_dtype == torch.float8_e4m3fn else 2e-3
                assert diff <= tol, (
                    f"winner={state.config.graph_ctas_per_sm} diff={diff} > {tol}"
                )
