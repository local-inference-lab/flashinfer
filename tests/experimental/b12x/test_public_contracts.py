"""Unit tests for the five public b12x contracts and compiler/memory/grid fixes."""

from __future__ import annotations

import importlib
import inspect
import threading
import types
import weakref

import pytest
import torch


def test_contextual_and_finalist_tuning_retired():
    import b12x.preparation as prep

    for removed in (
        "ContextCandidate",
        "ContextRaceResult",
        "Finalist",
        "FinalistPolicy",
        "FinalistRecord",
    ):
        assert not hasattr(prep, removed)
    assert not hasattr(prep.PreparationSession, "race_contexts")
    assert not hasattr(prep.Plan, "same_declaration_except_override")
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("b12x.preparation.context")


def test_discovery_compiler_context_tracks_inprocess_libdevice_switch(
    monkeypatch, tmp_path
):
    from triton import knobs
    from b12x.preparation import _discovery

    lib_a = tmp_path / "libdevice-a.bc"
    lib_b = tmp_path / "libdevice-b.bc"
    lib_a.write_bytes(b"libdevice-a")
    lib_b.write_bytes(b"libdevice-b")

    original_knob = getattr(knobs.nvidia, "libdevice_path", None)
    monkeypatch.delenv("TRITON_LIBDEVICE_PATH", raising=False)
    try:
        knobs.nvidia.libdevice_path = None
        before = _discovery._compiler_context((12, 0))
        knobs.nvidia.libdevice_path = str(lib_a)
        monkeypatch.setenv("TRITON_LIBDEVICE_PATH", str(lib_a))
        after_a = _discovery._compiler_context((12, 0))
        knobs.nvidia.libdevice_path = str(lib_b)
        monkeypatch.setenv("TRITON_LIBDEVICE_PATH", str(lib_b))
        after_b = _discovery._compiler_context((12, 0))
        assert before != after_a
        assert after_a != after_b
    finally:
        knobs.nvidia.libdevice_path = original_knob


def test_compile_plan_jit_compile_dispatch_is_thread_safe():
    from b12x._lib import compile_plan

    calls: list[tuple[str, int]] = []
    calls_lock = threading.Lock()
    barrier = threading.Barrier(4)
    errors: list[BaseException] = []

    class FakeJit:
        def __init__(self):
            self.fn = lambda: None

        def compile(self, src, target=None, options=None):
            with calls_lock:
                calls.append(("real", threading.get_ident()))
            return ("compiled", src)

    jit = FakeJit()
    compile_plan._ensure_jit_compile_dispatch(jit)
    dispatch_fn = jit.compile
    assert getattr(dispatch_fn, "__b12x_compile_dispatch__", False)

    def worker(mode: str):
        try:
            barrier.wait()
            for _ in range(50):
                assert jit.compile is dispatch_fn
                if mode == "plan":
                    with compile_plan.plan_compilations():
                        with pytest.raises(TypeError, match="Triton AST"):
                            # _plan_triton expects an ASTSource; reaching it proves dispatch!
                            jit.compile(object())
                elif mode == "forbid":
                    with compile_plan.forbid_lowering():
                        with pytest.raises(TypeError, match="Triton AST"):
                            jit.compile(object())
                elif mode == "serial":
                    with compile_plan.serialized_compilations():
                        with pytest.raises(TypeError, match="Triton AST"):
                            jit.compile(object())
                else:
                    assert jit.compile("n") == ("compiled", "n")
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    threads = [
        threading.Thread(target=worker, args=(mode,))
        for mode in ("plan", "forbid", "serial", "normal")
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert len(calls) == 50


def test_clear_tp_moe_caches_releases_w13_normalized_storages():
    from b12x.moe import fused_moe
    from b12x.moe.fused_moe import _impl

    w1 = torch.zeros((2, 8, 16), dtype=torch.uint8)
    s1 = torch.zeros((2, 8, 1), dtype=torch.uint8)
    reg_key = (w1.data_ptr(), s1.data_ptr())
    _impl._W13_NORMALIZED_STORAGES[reg_key] = (w1, s1)
    assert fused_moe.is_w13_normalized(w1, s1)

    ref_w1 = weakref.ref(w1)
    del w1, s1
    # Before clearing caches, the dict held a strong reference.
    assert ref_w1() is not None

    fused_moe.clear_caches()
    assert reg_key not in _impl._W13_NORMALIZED_STORAGES
    assert ref_w1() is None


def test_island_wide_row_reductions_enforce_blocks_ge_rows():
    from b12x.comm import pcie
    from b12x.comm.pcie._island_v4_wide import (
        _validate_wide_grid,
        get_island_mix7168_wide_launcher,
        get_island_norm3584_wide_launcher,
        get_island_resnorm7168_wide_launcher,
    )

    _validate_wide_grid(rows=33, blocks=64, active_blocks=8)
    _validate_wide_grid(rows=64, blocks=64, active_blocks=16)

    with pytest.raises(ValueError, match="blocks >= rows"):
        _validate_wide_grid(rows=40, blocks=32, active_blocks=8)
    with pytest.raises(ValueError, match="blocks <= 64"):
        _validate_wide_grid(rows=40, blocks=96, active_blocks=8)
    with pytest.raises(ValueError, match="1 <= rows <= 64"):
        _validate_wide_grid(rows=65, blocks=64, active_blocks=8)
    with pytest.raises(ValueError, match="active_blocks <= blocks"):
        _validate_wide_grid(rows=16, blocks=16, active_blocks=24)

    with pytest.raises(ValueError, match="blocks >= rows"):
        get_island_norm3584_wide_launcher(0, 48, 0, blocks=32)
    with pytest.raises(ValueError, match="blocks >= rows"):
        get_island_resnorm7168_wide_launcher(0, 48, 0, blocks=32)
    with pytest.raises(ValueError, match="blocks >= rows"):
        get_island_mix7168_wide_launcher(0, 48, 1, 0, 0, False, False, 0, blocks=32)

    owner_32 = types.SimpleNamespace(blocks=32)
    owner_64 = types.SimpleNamespace(blocks=64)
    assert pcie.supports_island_fused_rows(owner_32, 32)
    assert not pcie.supports_island_fused_rows(owner_32, 33)
    assert pcie.supports_island_fused_rows(owner_64, 64)
    assert not pcie.supports_island_fused_rows(owner_64, 65)
    assert not pcie.supports_island_fused_rows(owner_32, 25, mix_active_blocks=8)
    assert pcie.supports_island_fused_rows(owner_32, 24, mix_active_blocks=8)


def test_pcie_allreduce_and_dcp_accept_explicit_kwargs():
    from b12x.comm.pcie.pcie_allreduce import PCIeAllReduce
    from b12x.comm.pcie.pcie_dcp_a2a import PCIeDCPA2A, PCIeDCPA2APool
    from b12x.comm.pcie.pcie_hierarchical import PCIeHierarchicalAllReduce

    for method in (PCIeAllReduce.from_exchange_group, PCIeAllReduce.from_process_group):
        params = inspect.signature(method).parameters
        assert {
            "algorithm_override",
            "hierarchical_deferred_consumption",
            "hierarchical_threads",
        } <= params.keys()

    hier_params = inspect.signature(PCIeHierarchicalAllReduce.__init__).parameters
    assert {"threads", "deferred_consumption"} <= hier_params.keys()

    for fn in (
        PCIeDCPA2A.__init__,
        PCIeDCPA2A.from_exchange_group,
        PCIeDCPA2A.from_process_group,
        PCIeDCPA2APool.__init__,
        PCIeDCPA2APool.from_exchange_group,
        PCIeDCPA2APool.from_process_group,
    ):
        params = inspect.signature(fn).parameters
        assert {"threads", "block_limit"} <= params.keys()


_TEST_WORKER_INIT_EVENTS: list[str] = []


def _record_test_worker_init() -> None:
    _TEST_WORKER_INIT_EVENTS.append("ran")


def test_worker_initializer_hook_and_preparation_public_api(tmp_path):
    from b12x.preparation import (
        PreparationSession,
        register_worker_initializer,
        unregister_worker_initializer,
        worker_initializers,
    )
    from b12x.preparation._cache import SelectionCache

    ref = register_worker_initializer(_record_test_worker_init)
    try:
        assert ref in worker_initializers()
        # Idempotent registration
        assert register_worker_initializer(_record_test_worker_init) == ref
        assert worker_initializers().count(ref) == 1
    finally:
        unregister_worker_initializer(_record_test_worker_init)
    assert ref not in worker_initializers()

    cache = SelectionCache(
        tmp_path,
        {
            "schema_version": 23,
            "tuning_cache_version": 1,
        },
    )
    cache.set_agreed_records({"k": {"assignment": {"x": 1}}})
    assert cache.get("k")["assignment"]["x"] == 1

    with PreparationSession(device=torch.device("cpu")) as session:
        session.check_thread()
        session.synchronize()
        assert not session.is_cancelled()
        assert session.scratch_limit is None
        session.cancel_tuning()
        assert session.is_cancelled()


def test_public_capability_flags_replace_source_sniffing():
    from b12x.gemm import blockscaled, wo_projection
    from b12x.comm import roce
    from b12x.sequence import gdn_decode

    assert wo_projection.SUPPORTS_QUANTIZE_C_MULTIROW is True
    assert blockscaled.SUPPORTS_DENSE_RESIDUAL_EPILOGUE is True
    assert blockscaled.SUPPORTS_DENSE_ROPE_EPILOGUE is True
    assert blockscaled.SUPPORTS_K_ALIGNMENT_64 is True
    assert blockscaled.SUPPORTS_SWIGLU_QUANTIZE_ROWS is True
    assert isinstance(roce.PROXY_ABI_VERSION, int) and roce.PROXY_ABI_VERSION >= 1
    assert callable(gdn_decode.plan_kda_fused_verify)


def test_plan_kda_fused_verify_registers_as_preparation_plan():
    from b12x.preparation import CompileJob, Plan, plan_compile_jobs
    from b12x.sequence import gdn_decode

    recurrence_query = types.SimpleNamespace(
        recover_speculative_state=True,
        value_heads=4,
        key_heads=4,
        state_index_columns=4,
    )
    conv_query = types.SimpleNamespace(
        mode="decode",
        max_speculative_tokens=3,
        kernel_size=4,
        dilation=1,
        channels=3 * 4 * 128,
        round_before_silu=True,
    )
    recurrence_plan = types.SimpleNamespace(
        query=recurrence_query,
        contract=types.SimpleNamespace(
            encode_query=lambda q: {"value_heads": q.value_heads}
        ),
    )
    conv_plan = types.SimpleNamespace(
        query=conv_query,
        contract=types.SimpleNamespace(encode_query=lambda q: {"channels": q.channels}),
    )
    plan = gdn_decode.plan_kda_fused_verify(
        recurrence_plan,
        conv_plan,
        conv_weight=torch.empty((3 * 4 * 128, 4), dtype=torch.bfloat16),
        norm_weight=torch.empty((128,), dtype=torch.bfloat16),
        conv_state=torch.empty((8, 3 * 4 * 128, 3), dtype=torch.bfloat16),
    )
    assert isinstance(plan, Plan)
    jobs = plan_compile_jobs(plan, {}, None)
    assert len(jobs) == 1
    assert jobs[0].args[-1] == CompileJob.DEVICE_ORDINAL


def test_paged_kv_write_check_layout_signature():
    from b12x.attention import paged_kv_write

    tensor = torch.empty((4, 16), dtype=torch.bfloat16)
    paged_kv_write.check_layout(
        "sample", tensor, device=torch.device("cpu"), rank=2, align=16
    )
    with pytest.raises(ValueError, match="rank 3"):
        paged_kv_write.check_layout(
            "sample", tensor, device=torch.device("cpu"), rank=3, align=16
        )


def test_dense_gemm_swizzle_cap_functional_and_quantized_c_parity(monkeypatch):
    from b12x._lib.dense_gemm import execution, launch
    from b12x.gemm._shared import wo_mxfp8
    from b12x.gemm._shared.wo_mxfp8 import MXFP8Rows, wo_a_dense_gemm_mxfp8

    launch_compiled_calls: list[dict[str, object]] = []
    direct_compiled_calls: list[dict[str, object]] = []

    def _make_fake_get_compiled(log: list[dict[str, object]]):
        def fake_get_compiled(**kwargs):
            log.append(kwargs)

            def _runner(**call_kwargs):
                if kwargs.get("quantize_c"):
                    return call_kwargs.get("c_tensor_gpu")
                return call_kwargs["c_tensor_gpu"]

            return _runner

        return fake_get_compiled

    monkeypatch.setattr(
        launch,
        "_get_compiled_dense_gemm",
        _make_fake_get_compiled(launch_compiled_calls),
    )
    monkeypatch.setattr(
        execution,
        "_get_compiled_dense_gemm",
        _make_fake_get_compiled(direct_compiled_calls),
    )

    def _mxfp8_scale(rows: int, k: int, batch: int = 1) -> torch.Tensor:
        rb, kb = (rows + 127) // 128, (k // 32 + 3) // 4
        phys = torch.empty((batch, rb, kb, 32, 4, 4), dtype=torch.uint8)
        return phys.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0)

    # 1. swizzle_cap=8 in 1024 <= M < 4096 MXFP8 prefill with out=None stays on
    #    dense_gemm_launch_functional (no fallback to mutating dense_gemm_launch
    #    or direct_extra_launch).
    m, n, k = 1024, 4096, 4096
    a = torch.empty((m, k, 1), dtype=torch.float8_e4m3fn)
    b = torch.empty((n, k, 1), dtype=torch.float8_e4m3fn)
    sfa = _mxfp8_scale(m, k)
    sfb = _mxfp8_scale(n, k)

    functional_called = []
    real_functional = torch.ops.b12x.dense_gemm_launch_functional
    monkeypatch.setattr(
        torch.ops.b12x,
        "dense_gemm_launch_functional",
        lambda *args, **kwargs: (
            functional_called.append(args),
            real_functional(*args, **kwargs),
        )[1],
    )
    mutating_called = []
    monkeypatch.setattr(
        torch.ops.b12x,
        "dense_gemm_launch",
        lambda *args, **kwargs: mutating_called.append(args),
    )

    out = execution.dense_gemm(
        (a, sfa),
        (b, sfb),
        ab_dtype="float8_e4m3fn",
        sf_dtype="float8_e8m0fnu",
        c_dtype="bfloat16",
        sf_vec_size=32,
        sm_count=170,
        mma_tiler_mn=(128, 128),
        expected_m=m,
        _tile_k_override=64,
        _preserve_raster_override=True,
    )
    assert out is not None and out.shape == (m, n, 1)
    assert len(functional_called) == 1
    assert mutating_called == []
    assert direct_compiled_calls == []
    assert len(launch_compiled_calls) == 1
    assert launch_compiled_calls[-1]["swizzle_cap"] == 8
    assert launch_compiled_calls[-1]["split_k_all_m"] is False

    # 2. split_k_all_m=True (M=128, tile_m=64, split_k_slices=2) with out=None
    #    also preserves dense_gemm_launch_functional.
    m2, n2, k2 = 128, 1024, 4096
    a2 = torch.empty((m2, k2, 1), dtype=torch.float8_e4m3fn)
    b2 = torch.empty((n2, k2, 1), dtype=torch.float8_e4m3fn)
    out2 = execution.dense_gemm(
        (a2, _mxfp8_scale(m2, k2)),
        (b2, _mxfp8_scale(n2, k2)),
        ab_dtype="float8_e4m3fn",
        sf_dtype="float8_e8m0fnu",
        c_dtype="bfloat16",
        sf_vec_size=32,
        sm_count=170,
        mma_tiler_mn=(64, 128),
        expected_m=m2,
        _split_k_slices_override=2,
    )
    assert out2 is not None and out2.shape == (m2, n2, 1)
    assert len(functional_called) == 2
    assert mutating_called == []
    assert len(launch_compiled_calls) == 2
    assert launch_compiled_calls[-1]["split_k_all_m"] is True

    # 3. _quantized_c forwards hoisted swizzle_cap=8 into _get_compiled_dense_gemm
    #    and returns None when out is None.
    m3, n3, k3, groups = 1024, 256, 512, 2
    a3 = torch.empty((groups, m3, k3), dtype=torch.float8_e4m3fn).permute(1, 2, 0)
    b3 = torch.empty((groups, n3, k3), dtype=torch.float8_e4m3fn).permute(1, 2, 0)
    sfa3 = _mxfp8_scale(m3, k3, groups)
    sfb3 = _mxfp8_scale(n3, k3, groups)
    q_vals = torch.empty((m3, n3 * groups), dtype=torch.float8_e4m3fn)
    q_mma = _mxfp8_scale(m3, n3 * groups, 1)
    res_qc = execution.dense_gemm(
        (a3, sfa3),
        (b3, sfb3),
        ab_dtype="float8_e4m3fn",
        sf_dtype="float8_e8m0fnu",
        c_dtype="bfloat16",
        sf_vec_size=32,
        sm_count=170,
        mma_tiler_mn=(128, 128),
        expected_m=m3,
        _tile_k_override=64,
        _preserve_raster_override=True,
        _quantized_c=(q_vals, None, q_mma),
    )
    assert res_qc is None
    assert len(direct_compiled_calls) == 1
    assert direct_compiled_calls[-1]["quantize_c"] is True
    assert direct_compiled_calls[-1]["swizzle_cap"] == 8

    # 4. wo_a_dense_gemm_mxfp8(..., quantized_out=..., out=None) returns None.
    monkeypatch.setattr(wo_mxfp8, "_check_gpu_tensor", lambda _name, _tensor: None)
    monkeypatch.setattr(execution, "get_num_sm", lambda _device: 170)
    q_scale_rows = torch.empty((1, m3, (n3 * groups) // 32), dtype=torch.float8_e8m0fnu)
    x_rows = MXFP8Rows(values=a3, scale_rows=None, scale_mma=sfa3)
    w_rows = MXFP8Rows(values=b3, scale_rows=None, scale_mma=sfb3)
    q_rows = MXFP8Rows(values=q_vals, scale_rows=q_scale_rows, scale_mma=q_mma)
    wo_res = wo_a_dense_gemm_mxfp8(x_rows, w_rows, quantized_out=q_rows, expected_m=m3)
    assert wo_res is None


def test_dense_gemm_codegen_snapshot_and_strided_a_contract():
    from b12x.gemm import _tuning as dense_tuning

    snap = dense_tuning._codegen_snapshot()
    assert {
        "split_k_atomic",
        "fused_fp6_quant",
        "bk64_min_k",
        "exact_swizzle",
        "oob_tile_skip",
        "prefill_128x256",
    } <= set(snap.keys())

    def _mxfp8_scale(rows: int, k: int, batch: int = 1) -> torch.Tensor:
        rb, kb = (rows + 127) // 128, (k // 32 + 3) // 4
        phys = torch.empty((batch, rb, kb, 32, 4, 4), dtype=torch.uint8)
        return phys.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0)

    m, k, n = 4, 128, 128
    b = torch.empty((n, k, 1), dtype=torch.float8_e4m3fn)
    sfa = _mxfp8_scale(m, k)
    sfb = _mxfp8_scale(n, k)
    opts = {
        "ab_dtype": "float8_e4m3fn",
        "sf_dtype": "float8_e8m0fnu",
        "c_dtype": "bfloat16",
        "sf_vec_size": 32,
    }

    # Contiguous A keeps strided_a=False.
    a_contig = torch.empty((m, k, 1), dtype=torch.float8_e4m3fn)
    q_contig = dense_tuning.query_from_call(
        (a_contig, sfa), (b, sfb), entry_point="gemm.mm", options=opts
    )
    assert q_contig.strided_a is False

    # Non-contiguous row-strided A on batch==1 MXFP8 infers strided_a=True.
    a_strided = torch.empty((m, k + 64), dtype=torch.float8_e4m3fn)[:, :k].unsqueeze(-1)
    q_strided = dense_tuning.query_from_call(
        (a_strided, sfa), (b, sfb), entry_point="gemm.mm", options=opts
    )
    assert q_strided.strided_a is True

    # Explicit strided_a=False rejects strided A.
    with pytest.raises(ValueError, match="strided_a=True"):
        dense_tuning.query_from_call(
            (a_strided, sfa),
            (b, sfb),
            entry_point="gemm.mm",
            options={**opts, "strided_a": False},
        )

    # Non-contiguous A on non-MXFP8 without explicit strided_a does NOT spuriously
    # infer strided_a=True and fail validation.
    b_bfp8 = torch.empty((n, k, 1), dtype=torch.float8_e4m3fn)
    sfa_bfp8 = torch.empty((m, k // 128), dtype=torch.float32)
    sfb_bfp8 = torch.empty((n // 128, k // 128), dtype=torch.float32)
    opts_bfp8 = {
        "ab_dtype": "float8_e4m3fn",
        "sf_dtype": "float32",
        "c_dtype": "bfloat16",
        "sf_vec_size": 128,
        "block_fp8": True,
    }
    q_bfp8 = dense_tuning.query_from_call(
        (a_strided, sfa_bfp8),
        (b_bfp8, sfb_bfp8),
        entry_point="gemm.mm",
        options=opts_bfp8,
    )
    assert q_bfp8.strided_a is False

    # Explicit strided_a=True on non-MXFP8 is rejected.
    with pytest.raises(ValueError, match="requires batch==1 MXFP8"):
        dense_tuning.query_from_call(
            (a_contig, sfa_bfp8),
            (b_bfp8, sfb_bfp8),
            entry_point="gemm.mm",
            options={**opts_bfp8, "strided_a": True},
        )


def test_swiglu_down_write_scale_rows_false_accepts_placeholder_or_none():
    from b12x.gemm import blockscaled

    assert blockscaled.FusedSwiGLUDownQuery is blockscaled.SwiGLUDownQuery

    base_kwargs = dict(
        rows=4,
        width=64,
        padded_k=64,
        out_features=16,
        limit_finite=False,
        limit=0.0,
        round_silu=False,
        clamp_after_silu=False,
        swiglu_alpha=1.0,
        swiglu_beta=0.0,
        residual_capable=False,
    )
    q_default = blockscaled.FusedSwiGLUDownQuery(**base_kwargs)
    assert q_default.write_scale_rows is True
    q_no_rows = blockscaled.FusedSwiGLUDownQuery(**base_kwargs, write_scale_rows=False)
    assert q_no_rows.write_scale_rows is False

    quant_seen: list[tuple[torch.Tensor, ...]] = []
    dense_seen: list[dict[str, object]] = []

    def fake_quant(*args):
        quant_seen.append(args)

    def fake_dense(**kwargs):
        dense_seen.append(kwargs)

    gate_up = torch.zeros((4, 128), dtype=torch.bfloat16)
    vals = torch.zeros((4, 64), dtype=torch.float8_e4m3fn)
    smma = torch.zeros((1, 1, 1, 32, 4, 4), dtype=torch.uint8)
    wvals = torch.zeros((16, 64), dtype=torch.float8_e4m3fn)
    wmma = torch.zeros((1, 1, 1, 32, 4, 4), dtype=torch.uint8)
    out = torch.zeros((4, 16), dtype=torch.bfloat16)

    plan = blockscaled.plan_swiglu_down(q_no_rows, device=torch.device("cpu"))
    state = blockscaled.SwiGLUDownState(
        query=q_no_rows,
        device=torch.device("cpu"),
        swiglu_quant=fake_quant,
        dense=fake_dense,
        dense_residual=None,
        alpha_one=torch.ones((1,), dtype=torch.float32),
    )
    plan._install(
        types.SimpleNamespace(
            config=None,
            state=state,
            scratch=(),
            closed=False,
            device=types.SimpleNamespace(ordinal=0),
        )
    )

    placeholder = torch.full((1, 1), 0x5A, dtype=torch.uint8)
    blockscaled.run_swiglu_down(
        plan, gate_up, vals, placeholder, smma, wvals, wmma, out
    )
    blockscaled.run_swiglu_down(plan, gate_up, vals, None, smma, wvals, wmma, out)
    assert len(quant_seen) == 2
    assert len(dense_seen) == 2
    # Placeholder is never touched and scale_mma is forwarded as aligned dummy.
    assert quant_seen[0][2] is smma
    assert quant_seen[1][2] is smma
    assert int(placeholder[0, 0].item()) == 0x5A

    # When write_scale_rows=True, None or (1, 1) placeholder is rejected.
    state_write = blockscaled.SwiGLUDownState(
        query=q_default,
        device=torch.device("cpu"),
        swiglu_quant=fake_quant,
        dense=fake_dense,
        dense_residual=None,
        alpha_one=torch.ones((1,), dtype=torch.float32),
    )
    with pytest.raises(ValueError, match="scale_rows is required"):
        state_write.run(gate_up, vals, None, smma, wvals, wmma, out)
    with pytest.raises(ValueError, match="scale_rows must have"):
        state_write.run(gate_up, vals, placeholder, smma, wvals, wmma, out)


def test_public_boundary_exports_wo_projection():
    from b12x._lib.quant import mxfp8_rows
    from b12x.gemm import wo_projection
    from b12x.gemm.wo_projection import api as wo_api

    assert callable(wo_projection.run_prequantized_out)
    assert wo_projection.run_prequantized_out_op is wo_api._run_prequantized_out
    _, threads = mxfp8_rows.swiglu_mxfp8_rows_quant_launch_options(3072)
    assert threads == 128


def test_wo_projection_run_out_accepts_none_scale_rows_cpu(monkeypatch):
    from b12x.gemm import wo_projection
    from b12x.gemm.wo_projection import api as wo_api
    from b12x.gemm._shared.wo_mxfp8 import MXFP8Rows, WOProjectionMXFP8Weights
    from b12x.gemm.wo_projection._tuning import TUNING, WoProjectionQuery
    from b12x.preparation import Plan

    monkeypatch.setattr(
        wo_api, "require_prepared", lambda plan, _cid, _dev=None: plan._prepared.state
    )

    q = WoProjectionQuery(
        dtype="bfloat16",
        max_tokens=4,
        groups=2,
        group_width=128,
        rank=64,
        hidden=128,
    )
    bound_weights = []

    class _FakeState:
        def bind(self, **kwargs):
            bound_weights.append(kwargs["weights"])
            return kwargs

        def run(self, binding):
            binding["out"].fill_(1.0)

    plan = Plan(
        contract=TUNING,
        query=q,
        _compile_jobs=lambda *_: (),
        _memory_requirements=lambda *_: None,
        _materialize=lambda *_: None,
    )
    plan._install(
        types.SimpleNamespace(
            config=None,
            state=_FakeState(),
            scratch=(),
            closed=False,
            device=types.SimpleNamespace(ordinal=0),
        )
    )
    src = torch.zeros((4, 2, 128), dtype=torch.bfloat16)
    out = torch.zeros((4, 128), dtype=torch.bfloat16)
    scratch = torch.zeros((64,), dtype=torch.uint8)
    wo_a = MXFP8Rows(
        values=torch.zeros((64, 128, 2), dtype=torch.float8_e4m3fn),
        scale_rows=None,
        scale_mma=torch.zeros((32, 4, 1, 4, 1, 2), dtype=torch.float8_e8m0fnu),
    )
    wo_b = MXFP8Rows(
        values=torch.zeros((128, 128, 1), dtype=torch.float8_e4m3fn),
        scale_rows=None,
        scale_mma=torch.zeros((32, 4, 1, 4, 1, 1), dtype=torch.float8_e8m0fnu),
    )
    weights = WOProjectionMXFP8Weights(wo_a, wo_b, 2, 128, 64, 128, False)
    res = wo_projection.run_out(src, weights, out=out, scratch=scratch, plan=plan)
    assert res is out
    assert float(out[0, 0].item()) == 1.0
    assert len(bound_weights) == 1
    assert bound_weights[0].wo_a.scale_rows is None
    assert bound_weights[0].wo_b.scale_rows is None


def test_quantize_pack_ffn_shard_input_validation_cpu():
    from b12x._lib.quant.mxfp8_rows import quantize_pack_ffn_shard_cute

    rows, hidden, top_k = 4, 256, 4
    total_bytes = hidden + hidden // 32 + 8 * top_k
    x = torch.zeros((rows, hidden), dtype=torch.bfloat16)
    ids = torch.zeros((rows, top_k), dtype=torch.int32)
    wts = torch.zeros((rows, top_k), dtype=torch.float32)
    out = torch.zeros((rows, total_bytes), dtype=torch.uint8)

    # Non-CUDA rejected cleanly.
    with pytest.raises(ValueError, match="CUDA"):
        quantize_pack_ffn_shard_cute(x, ids, wts, out)
    # Wrong route_ids dtype (e.g. torch.topk's int64) rejected.
    with pytest.raises(ValueError, match="int32"):
        quantize_pack_ffn_shard_cute(x, ids.to(torch.int64), wts, out)
    # Wrong route_ids ndim rejected.
    with pytest.raises(ValueError, match="2D"):
        quantize_pack_ffn_shard_cute(x, ids.view(-1), wts, out)
    # Wrong route_ids rows rejected.
    with pytest.raises(ValueError, match="shape"):
        quantize_pack_ffn_shard_cute(
            x, torch.zeros((rows + 1, top_k), dtype=torch.int32), wts, out
        )
    # Wrong route_weights dtype rejected.
    with pytest.raises(ValueError, match="float32"):
        quantize_pack_ffn_shard_cute(x, ids, wts.to(torch.bfloat16), out)
    # Wrong route_weights shape rejected.
    with pytest.raises(ValueError, match="shape"):
        quantize_pack_ffn_shard_cute(
            x, ids, torch.zeros((rows, top_k + 1), dtype=torch.float32), out
        )
    # Misaligned out rejected (8-byte alignment for total_bytes % 8 == 0).
    raw8 = torch.zeros(rows * total_bytes + 8, dtype=torch.uint8)
    with pytest.raises(ValueError, match="8-byte aligned"):
        quantize_pack_ffn_shard_cute(x, ids, wts, raw8[4 : 4 + rows * total_bytes])
    # Misaligned out rejected (4-byte alignment for total_bytes % 8 == 4).
    hidden4 = 128
    tb4 = hidden4 + hidden4 // 32 + 8 * top_k
    assert tb4 % 8 == 4
    x4 = torch.zeros((rows, hidden4), dtype=torch.bfloat16)
    raw4 = torch.zeros(rows * tb4 + 8, dtype=torch.uint8)
    with pytest.raises(ValueError, match="4-byte aligned"):
        quantize_pack_ffn_shard_cute(x4, ids, wts, raw4[2 : 2 + rows * tb4])
    # Non-uint8 out dtype rejected.
    with pytest.raises(ValueError, match="torch.uint8"):
        quantize_pack_ffn_shard_cute(
            x, ids, wts, torch.zeros((rows, total_bytes), dtype=torch.int8)
        )
    # Non-contiguous out rejected.
    with pytest.raises(ValueError, match="contiguous"):
        quantize_pack_ffn_shard_cute(
            x,
            ids,
            wts,
            torch.zeros((rows, total_bytes + 16), dtype=torch.uint8)[:, :total_bytes],
        )


def test_split_wo_b_custom_ops_declare_scratch_mutation_cpu():
    from b12x.gemm import wo_projection  # noqa: F401

    for op_name in ("wo_projection_wo_b", "wo_projection_prequantized_wo_b"):
        op = getattr(torch.ops.b12x, op_name).default
        mutated = {
            arg.name
            for arg in op._schema.arguments
            if arg.alias_info is not None and arg.alias_info.is_write
        }
        assert mutated == {"out", "scratch"}, f"{op_name} mutated={mutated}"


def test_v15_241_sk_workspace_gating_and_swiglu_down_default_cutedsl_cpu(monkeypatch):
    from b12x._lib.dense_gemm._prefill_128x256 import streamk_required_bytes
    from b12x._lib.dense_gemm.config import _DenseGemmPlan
    from b12x.gemm import _tuning as dense_tuning
    from b12x.gemm.blockscaled import _epilogues, _tuning as bs_tuning
    from b12x.preparation.device import DeviceIdentity

    sm120 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell")
    sk_bytes = streamk_required_bytes(1024, 5120, 1, 4096, 188)
    assert sk_bytes > 0

    # 1. DenseGemmQuery: owned workspace rejects v15_241_sk; provided accepts it when sized.
    q_owned = dense_tuning.DenseGemmQuery(
        recipe="mxfp8",
        entry_point="gemm.mm",
        weight_storage="native",
        output_dtype="bfloat16",
        batch=1,
        max_rows=1024,
        in_features=4096,
        out_features=5120,
        workspace_form="owned",
    )
    sk_cfg = dense_tuning.DenseGemmConfig(
        backend="cutedsl",
        tile_m=128,
        tile_n=256,
        tile_k=64,
        load_path="tma",
        swap_ab=False,
        split_k_slices=1,
        large_m_unroll=True,
        target_occupancy=None,
        preserve_raster=False,
        prefill_variant="v15_241_sk",
    )
    with pytest.raises(ValueError, match="workspace_form='provided'"):
        dense_tuning.validate_config(q_owned, sk_cfg, sm120)
    assert all(
        c.prefill_variant != "v15_241_sk"
        for _, c in dense_tuning.TUNING.choices(q_owned, sm120)
    )

    q_small = dense_tuning.DenseGemmQuery(
        recipe="mxfp8",
        entry_point="gemm.mm",
        weight_storage="native",
        output_dtype="bfloat16",
        batch=1,
        max_rows=1024,
        in_features=4096,
        out_features=5120,
        workspace_form="provided",
        workspace_nbytes=sk_bytes - 4,
    )
    with pytest.raises(ValueError, match="smaller than"):
        dense_tuning.validate_config(q_small, sk_cfg, sm120)
    assert all(
        c.prefill_variant != "v15_241_sk"
        for _, c in dense_tuning.TUNING.choices(q_small, sm120)
    )

    q_prov = dense_tuning.DenseGemmQuery(
        recipe="mxfp8",
        entry_point="gemm.mm",
        weight_storage="native",
        output_dtype="bfloat16",
        batch=1,
        max_rows=1024,
        in_features=4096,
        out_features=5120,
        workspace_form="provided",
        workspace_nbytes=sk_bytes,
    )
    dense_tuning.validate_config(q_prov, sk_cfg, sm120)
    assert any(
        c.prefill_variant == "v15_241_sk"
        for _, c in dense_tuning.TUNING.choices(q_prov, sm120)
    )

    # 2. BlockscaledQuery: owned workspace rejects v15_241_sk; provided allows it.
    bs_owned = bs_tuning.BlockscaledQuery(
        recipe="mxfp8",
        num_tokens=1024,
        in_features=4096,
        padded_in_features=4096,
        out_features=5120,
        workspace_form="owned",
    )
    bs_sk_cfg = bs_tuning.BlockscaledConfig(
        mode="quantized",
        dense_config=dense_tuning.TUNING.config_payload(
            dense_tuning.DenseGemmConfig(
                backend="cutedsl",
                tile_m=128,
                tile_n=256,
                tile_k=64,
                load_path="tma",
                swap_ab=False,
                split_k_slices=1,
                large_m_unroll=True,
                target_occupancy=None,
                preserve_raster=False,
            )
        ),
        prefill_variant="v15_241_sk",
    )
    with pytest.raises(ValueError, match="workspace_form='provided'"):
        bs_tuning._validate_config(bs_owned, bs_sk_cfg, sm120)
    assert all(
        c.prefill_variant != "v15_241_sk"
        for _, c in bs_tuning.TUNING.choices(bs_owned, sm120)
    )

    bs_prov = bs_tuning.BlockscaledQuery(
        recipe="mxfp8",
        num_tokens=1024,
        in_features=4096,
        padded_in_features=4096,
        out_features=5120,
        workspace_form="provided",
    )
    bs_tuning._validate_config(bs_prov, bs_sk_cfg, sm120)
    assert any(
        c.prefill_variant == "v15_241_sk"
        for _, c in bs_tuning.TUNING.choices(bs_prov, sm120)
    )

    # 3. SwiGLUDown explicit 128x256 tactic and default tactic="cutedsl" Stream-K resolution.
    assert (
        _epilogues.swiglu_down_streamk_bytes(
            1024, 5120, 4096, 188, tactic="cutedsl_128x256_k64"
        )
        == sk_bytes
    )
    monkeypatch.setattr(
        _epilogues,
        "_select_default_dense_gemm_plan",
        lambda *args, **kwargs: _DenseGemmPlan(
            mma_tiler_mn=(128, 256), load_path="tma", swap_ab=False
        ),
    )
    assert (
        _epilogues.swiglu_down_streamk_bytes(1024, 5120, 4096, 188, tactic="cutedsl")
        == sk_bytes
    )
    sw_q = _epilogues.SwiGLUDownQuery(
        rows=1024,
        width=4096,
        padded_k=4096,
        out_features=5120,
        limit_finite=False,
        limit=0.0,
        round_silu=False,
        clamp_after_silu=False,
        swiglu_alpha=1.0,
        swiglu_beta=0.0,
        residual_capable=False,
    )
    sw_plan = _epilogues.plan_swiglu_down(sw_q, device=torch.device("cpu"))
    mem_req = sw_plan._memory_requirements(
        None, types.SimpleNamespace(ordinal=0, identity=sm120)
    )
    assert len(mem_req.scratch) == 1
    assert mem_req.scratch[0].nbytes == sk_bytes
