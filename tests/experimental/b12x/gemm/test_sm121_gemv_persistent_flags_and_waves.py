"""CPU and CUDA-graph GPU tests for persistent split-K flags, SM121 GEMV tuning, and pipelined NVFP4 TC-GEMV."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.gemm import bf16_gemv, blockscaled, wo_projection as wo
from b12x.gemm._shared.wo_mxfp8 import (
    materialize_mxfp8_scale_rows,
    quantize_wo_projection_weights_mxfp8_torch,
)
from b12x.gemm.bf16_gemv._tuning import (
    TUNING as BF16_TUNING,
    GemvConfig,
    GemvQuery,
    _tc_split_k_candidates,
)
from b12x.gemm.blockscaled import _mxfp8_tc_gemv as mxfp8_tc
from b12x.gemm.blockscaled import _nvfp4_tc_gemv as nvfp4_tc
from b12x.gemm.blockscaled._tuning import (
    TUNING as BS_TUNING,
    BlockscaledConfig,
    BlockscaledQuery,
)
from b12x.gemm.wo_projection import _preparation as wo_prep
from b12x.gemm.wo_projection import _tc_gemv as wo_tc
from b12x.gemm.wo_projection._tuning import (
    TUNING as WO_TUNING,
    WoProjectionConfig,
    WoProjectionQuery,
)
from b12x.preparation import DeviceIdentity, PreparationSession, PreparedCall
from b12x.testing.reference.helpers import require_b12x

from .test_blockscaled_a16 import (
    assert_close,
    make_weight,
    make_workspace,
    prepared_execution,
)

GB10 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
SM120 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell")


def _forbid_zero_u32_async(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fail(*_args, **_kwargs):
        raise AssertionError(
            "zero_u32_async must not run when dedicated persistent flags are bound"
        )

    monkeypatch.setattr("b12x._lib.utils.device.zero_u32_async", _fail)
    monkeypatch.setattr(mxfp8_tc, "zero_u32_async", _fail)
    monkeypatch.setattr(nvfp4_tc, "zero_u32_async", _fail)
    monkeypatch.setattr(wo_tc, "zero_u32_async", _fail)


def _dequant_wo_weights(weights):
    sr_a = materialize_mxfp8_scale_rows(weights.wo_a)
    w_a_deq = weights.wo_a.values.permute(2, 0, 1).float() * torch.exp2(
        sr_a.view(torch.uint8).float() - 127.0
    ).repeat_interleave(32, dim=-1)
    sr_b = materialize_mxfp8_scale_rows(weights.wo_b)
    w_b_deq = weights.wo_b.values.float() * torch.exp2(
        sr_b.view(torch.uint8).squeeze(0).float() - 127.0
    ).repeat_interleave(32, dim=-1)
    return w_a_deq, w_b_deq


# ---------------------------------------------------------------------------
# Host-only tuning & contract tests
# ---------------------------------------------------------------------------


def test_sm121_wo_a_defaults_to_split_k2_auto_dsmem_while_sm120_stays_split_k1():
    for op in ("plain", "inv_rope"):
        inv_kw = (
            dict(heads_per_group=8, nope_dim=448, rope_dim=64, cos_sin_dtype="float32")
            if op == "inv_rope"
            else {}
        )
        for m in (1, 4, 5, 7, 8):
            q = WoProjectionQuery(
                dtype="bfloat16",
                max_tokens=m,
                groups=2,
                group_width=4096,
                rank=1024,
                hidden=5120,
                operation=op,
                **inv_kw,
            )
            cfg_gb10 = WO_TUNING.default_config(q, GB10)
            assert cfg_gb10 == WoProjectionConfig(
                backend="a16_tc_gemv",
                decode_tile_n=16,
                wo_a_split_k=2,
                wo_b_split_k=2,
                wo_a_warps=8,
                wo_b_warps=8,
            )
            WO_TUNING.validate_config(q, cfg_gb10, GB10)
            assert cfg_gb10 in {c for _, c in WO_TUNING.choices(q, GB10)}

            cfg_sm120 = WO_TUNING.default_config(q, SM120)
            if op == "inv_rope":
                assert cfg_sm120.wo_a_split_k == 1
                assert cfg_sm120.wo_b_split_k == 1
            else:
                assert cfg_sm120.backend == "mxfp8"


def test_sm121_blockscaled_tc_gemv_exposes_even_warp_and_wave_split_candidates():
    def _q(m: int, n: int, k: int) -> BlockscaledQuery:
        return BlockscaledQuery(
            recipe="mxfp8",
            num_tokens=m,
            in_features=k,
            padded_in_features=k,
            out_features=n,
            activation_mode="auto",
            source_contiguous=True,
        )

    # wq_b (8192x1280): exposes eff_warps=5 (cpw=4 even) and warps=2 (cpw=10 even).
    q_wqb = _q(4, 8192, 1280)
    wqb_tc = [
        c for _, c in BS_TUNING.choices(q_wqb, GB10) if c.a16_backend == "tc_gemv"
    ]
    assert any(c.split_k == 1 and c.mma_warps == 8 for c in wqb_tc)
    assert any(c.split_k == 1 and c.mma_warps == 2 for c in wqb_tc)
    assert mxfp8_tc.effective_mxfp8_tc_gemv_warps(1280, 1, 8) == 5

    # QKV (1792x5120): exposes split_k=2 DSMEM, split_k=4 (eff_warps=5 even), and split_k=5 (560 CTAs).
    q_qkv = _q(4, 1792, 5120)
    qkv_tc = [
        c for _, c in BS_TUNING.choices(q_qkv, GB10) if c.a16_backend == "tc_gemv"
    ]
    assert any(
        c.split_k == 2 and c.mma_warps == 4 and c.tc_gemv_dsmem is None for c in qkv_tc
    )
    assert any(c.split_k == 4 and c.mma_warps == 8 for c in qkv_tc)
    assert any(c.split_k == 5 and c.mma_warps == 4 for c in qkv_tc)
    assert any(c.split_k == 5 and c.mma_warps == 8 for c in qkv_tc)
    assert mxfp8_tc.effective_mxfp8_tc_gemv_warps(5120, 4, 8) == 5

    # SharedDown (5120x576, 9 K-chunks): mma_warps=2 resolves to eff_warps=1
    # (single-warp b=32 CTA), which collapses under concurrent overlap; SM121
    # must reject mma_warps=2 when eff_w2 < 2 and keep mma_warps=4 (eff_warps=3).
    assert mxfp8_tc.effective_mxfp8_tc_gemv_warps(576, 1, 2) == 1
    assert mxfp8_tc.effective_mxfp8_tc_gemv_warps(576, 1, 4) == 3
    for m_sdown in (1, 4, 5, 7, 8):
        q_sdown = _q(m_sdown, 5120, 576)
        sdown_tc = [
            c
            for _, c in BS_TUNING.choices(q_sdown, GB10)
            if c.a16_backend == "tc_gemv" and c.split_k == 1
        ]
        assert not any(c.mma_warps == 2 for c in sdown_tc)
        assert any(c.mma_warps == 4 for c in sdown_tc)

    # Engram (25600x1536): exposes warps=2, 4, 8 on SM121.
    q_engram = _q(5, 25600, 1536)
    engram_tc = [
        c for _, c in BS_TUNING.choices(q_engram, GB10) if c.a16_backend == "tc_gemv"
    ]
    assert {c.mma_warps for c in engram_tc if c.split_k == 1} == {2, 4, 8}

    # SM120 search space does not emit the SM121-only odd-warp/sk=5 additions.
    wqb_sm120 = [
        c for _, c in BS_TUNING.choices(q_wqb, SM120) if c.a16_backend == "tc_gemv"
    ]
    assert not any(c.split_k == 1 and c.mma_warps == 8 for c in wqb_sm120)
    qkv_sm120 = [
        c for _, c in BS_TUNING.choices(q_qkv, SM120) if c.a16_backend == "tc_gemv"
    ]
    assert not any(c.split_k == 5 for c in qkv_sm120)


def test_sm121_bf16_router_384x5120_exposes_4x_sm_split_k8():
    q = GemvQuery(
        source_dtype="bfloat16",
        weight_dtype="bfloat16",
        max_rows=5,
        in_features=5120,
        out_features=384,
        source_contiguous=True,
        source_aligned=True,
        weight_contiguous=True,
        weight_aligned=True,
        output_dtype="float32",
        output_contiguous=True,
        output_aligned=True,
        bias_dtype=None,
    )
    splits = _tc_split_k_candidates(q, GB10)
    assert {2, 4, 5, 8} <= set(splits)
    choices = {c for _, c in BF16_TUNING.choices(q, GB10)}
    assert GemvConfig(backend="tc", split_k=4) in choices
    assert GemvConfig(backend="tc", split_k=8) in choices
    # N=512 keeps sk=8 (256 CTAs > 192) pruned on 48-SM GB10.
    q_512 = replace(q, out_features=512, in_features=2048)
    assert 4 in _tc_split_k_candidates(q_512, GB10)
    assert 8 not in _tc_split_k_candidates(q_512, GB10)


def test_prepare_tc_gemv_rope_reports_tc_flags_bytes_without_implicit_allocation_cpu(
    monkeypatch: pytest.MonkeyPatch,
):
    """prepare_tc_gemv_rope exposes tc_flags_bytes without implicitly allocating CUDA flag tensors."""
    from types import SimpleNamespace
    from b12x.gemm.blockscaled import _epilogues as bs_epilogues

    monkeypatch.setattr(bs_epilogues, "load_programs", lambda *_a, **_kw: None)

    def _make_plan(split_k: int, use_dsmem: bool):
        monkeypatch.setattr(
            bs_epilogues,
            "compile_mxfp8_tc_gemv_rope",
            lambda *_a, **_kw: SimpleNamespace(use_dsmem=use_dsmem),
        )
        cfg = BlockscaledConfig(
            mode="a16",
            tile_m=16,
            tile_n=16,
            tile_k=64,
            split_k=split_k,
            mma_warps=4,
            a16_backend="tc_gemv",
        )
        q = BlockscaledQuery(
            recipe="mxfp8",
            num_tokens=4,
            in_features=5120,
            padded_in_features=5120,
            out_features=1792,
            activation_mode="a16",
            source_contiguous=True,
        )
        state = SimpleNamespace(config=cfg, query=q, device=torch.device("cpu"))
        return SimpleNamespace(prepared=SimpleNamespace(state=state))

    plan_sk5 = _make_plan(split_k=5, use_dsmem=False)
    r_unbound = blockscaled.prepare_tc_gemv_rope(plan_sk5, head_dim=128, rope_dim=64)
    assert r_unbound is not None
    assert r_unbound.tc_flags is None
    assert r_unbound.tc_flags_bytes >= 128
    assert r_unbound.tc_flags_bytes % 4 == 0

    explicit_flags = torch.zeros(r_unbound.tc_flags_bytes // 4, dtype=torch.uint32)
    r_bound = blockscaled.prepare_tc_gemv_rope(
        plan_sk5, head_dim=128, rope_dim=64, flags=explicit_flags
    )
    assert r_bound is not None
    assert r_bound.tc_flags is explicit_flags
    assert r_bound.tc_flags_bytes == r_unbound.tc_flags_bytes

    plan_dsmem = _make_plan(split_k=2, use_dsmem=True)
    r_dsmem = blockscaled.prepare_tc_gemv_rope(plan_dsmem, head_dim=128, rope_dim=64)
    assert r_dsmem is not None
    assert r_dsmem.tc_flags is None
    assert r_dsmem.tc_flags_bytes == 0

    plan_sk1 = _make_plan(split_k=1, use_dsmem=False)
    r_sk1 = blockscaled.prepare_tc_gemv_rope(plan_sk1, head_dim=128, rope_dim=64)
    assert r_sk1 is not None
    assert r_sk1.tc_flags is None
    assert r_sk1.tc_flags_bytes == 0


# ---------------------------------------------------------------------------
# GPU CUDA-graph multi-replay & zero-memset verification tests
# ---------------------------------------------------------------------------


def test_wo_projection_persistent_flags_zero_memset_cuda_graph_gpu(
    monkeypatch: pytest.MonkeyPatch,
):
    """WO bind/run, run_out(..., woa_flags, wob_flags), and split run_wo_a/b emit 0 zero_u32_async."""
    device = require_b12x()
    wo_prep.compile_a16_wo_a.cache_clear()
    wo_prep.compile_a16_wo_b.cache_clear()
    wo_tc.compile_grouped_woa_tc_gemv.cache_clear()
    mxfp8_tc.compile_mxfp8_tc_gemv.cache_clear()

    torch.manual_seed(48101)
    m, groups, rank, width, hidden = 4, 2, 1024, 4096, 5120
    w_a = (torch.randn((groups, rank, width), device=device) * 0.03).bfloat16()
    w_b = (torch.randn((hidden, groups * rank), device=device) * 0.03).bfloat16()
    weights = quantize_wo_projection_weights_mxfp8_torch(w_a, w_b)
    w_a_deq, w_b_deq = _dequant_wo_weights(weights)

    caps = wo.Caps(
        device=device,
        max_tokens=m,
        groups=groups,
        group_width=width,
        rank=rank,
        hidden=hidden,
    )
    cfg = WoProjectionConfig(
        backend="a16_tc_gemv",
        decode_tile_n=16,
        wo_a_split_k=2,
        wo_b_split_k=2,
        wo_a_warps=8,
        wo_b_warps=8,
        wo_a_dsmem=False,
        wo_b_dsmem=False,
    )
    plan = wo.plan(caps, override=cfg)
    src = (torch.randn((m, groups, width), device=device) * 0.2).bfloat16()
    out_bind = torch.full(
        (m, hidden), float("nan"), dtype=torch.bfloat16, device=device
    )
    out_op = torch.full((m, hidden), float("nan"), dtype=torch.bfloat16, device=device)
    out_split = torch.full(
        (m, hidden), float("nan"), dtype=torch.bfloat16, device=device
    )

    with PreparationSession(device=device, autotune=False, compile_workers=1) as sess:
        sess.prepare(
            (
                plan.request(
                    name="wo-pflags",
                    prepare_call=lambda _st: PreparedCall(run=lambda: None),
                ),
            )
        )
        assert plan.memory_requirements().persistent == ()
        (spec,) = plan.scratch_specs()
        sc_bind = torch.full(spec.shape, 0xFF, dtype=spec.dtype, device=device)
        sc_op = torch.full(spec.shape, 0xFF, dtype=spec.dtype, device=device)
        sc_split = torch.full(spec.shape, 0xFF, dtype=spec.dtype, device=device)

        # Two bindings sharing one Plan own disjoint persistent flag tensors.
        b1 = wo.bind(
            plan, scratch=sc_bind, source_tgd=src, weights=weights, out=out_bind
        )
        b2 = wo.bind(
            plan, scratch=sc_bind, source_tgd=src, weights=weights, out=out_bind
        )
        assert (
            b1.woa_persistent_flags is not None and b2.woa_persistent_flags is not None
        )
        assert (
            b1.wob_persistent_flags is not None and b2.wob_persistent_flags is not None
        )
        assert b1.woa_persistent_flags.data_ptr() != b2.woa_persistent_flags.data_ptr()
        assert b1.wob_persistent_flags.data_ptr() != b2.wob_persistent_flags.data_ptr()

        op_woa_fl, op_wob_fl = wo.allocate_persistent_flags(plan)
        sp_woa_fl, sp_wob_fl = wo.allocate_persistent_flags(plan)
        assert op_woa_fl is not None and op_wob_fl is not None
        assert sp_woa_fl is not None and sp_wob_fl is not None

        _forbid_zero_u32_async(monkeypatch)

        # Warmup eager launch with forbidden zero_u32_async.
        wo.run(binding=b1, plan=plan)
        wo.run_out(
            src,
            weights,
            out=out_op,
            scratch=sc_op,
            plan=plan,
            woa_flags=op_woa_fl,
            wob_flags=op_wob_fl,
        )
        dep = wo.run_wo_a(
            src, weights.wo_a, scratch=sc_split, plan=plan, flags=sp_woa_fl
        )
        wo.run_wo_b(
            dep,
            weights.wo_b,
            out=out_split,
            scratch=sc_split,
            plan=plan,
            flags=sp_wob_fl,
        )
        torch.cuda.synchronize(device)

        graph = torch.cuda.CUDAGraph()
        with kernel_resolution_guard("wo persistent flags capture"):
            with torch.cuda.graph(graph):
                wo.run(binding=b1, plan=plan)
                wo.run_out(
                    src,
                    weights,
                    out=out_op,
                    scratch=sc_op,
                    plan=plan,
                    woa_flags=op_woa_fl,
                    wob_flags=op_wob_fl,
                )
                dep_g = wo.run_wo_a(
                    src, weights.wo_a, scratch=sc_split, plan=plan, flags=sp_woa_fl
                )
                wo.run_wo_b(
                    dep_g,
                    weights.wo_b,
                    out=out_split,
                    scratch=sc_split,
                    plan=plan,
                    flags=sp_wob_fl,
                )
            try:
                for step in range(12):
                    src.normal_(std=0.2)
                    sc_bind.fill_(0xFF)
                    sc_op.fill_(0xFF)
                    sc_split.fill_(0xFF)
                    out_bind.fill_(float("nan"))
                    out_op.fill_(float("nan"))
                    out_split.fill_(float("nan"))
                    graph.replay()
                    torch.cuda.synchronize(device)
                    mid = torch.einsum("tgd,grd->tgr", src.float(), w_a_deq).reshape(
                        m, groups * rank
                    )
                    ref = mid.to(torch.bfloat16).float() @ w_b_deq.T
                    for out in (out_bind, out_op, out_split):
                        assert torch.isfinite(out).all()
                        torch.testing.assert_close(
                            out.float(), ref, rtol=3e-2, atol=3e-2
                        )
                    torch.testing.assert_close(out_op, out_bind, rtol=0, atol=0)
                    torch.testing.assert_close(out_split, out_bind, rtol=0, atol=0)
                    # Self-reset invariant: all persistent flags return to 0 after every replay.
                    for fl in (
                        b1.woa_persistent_flags,
                        b1.wob_persistent_flags,
                        op_woa_fl,
                        op_wob_fl,
                        sp_woa_fl,
                        sp_wob_fl,
                    ):
                        assert int(fl.sum().item()) == 0, f"step {step}: flag not reset"
            finally:
                graph.reset()


@pytest.mark.parametrize("with_out", [False, True])
@pytest.mark.parametrize("with_workspace", [False, True])
def test_blockscaled_mxfp8_persistent_flags_custom_ops_zero_memset_gpu(
    monkeypatch: pytest.MonkeyPatch,
    with_out: bool,
    with_workspace: bool,
):
    """MXFP8 TC-GEMV persistent_flags custom ops and bind() emit 0 zero_u32_async across all 4 combos."""
    device = require_b12x()
    mxfp8_tc.compile_mxfp8_tc_gemv.cache_clear()

    torch.manual_seed(48201 + int(with_out) * 10 + int(with_workspace))
    m, n, k = 5, 1152, 5120
    weight, decoded, _ = make_weight("mxfp8", n, k)
    source = torch.randn((m, k), dtype=torch.bfloat16, device=device) * 0.25
    out = (
        torch.full((m, n), float("nan"), dtype=torch.bfloat16, device=device)
        if with_out
        else None
    )
    cfg = BlockscaledConfig(
        mode="a16",
        tile_m=16,
        tile_n=16,
        tile_k=64,
        split_k=5,
        mma_warps=4,
        a16_backend="tc_gemv",
    )
    ws = (
        make_workspace(
            source, weight, activation_mode="a16", out=out, expected_m=m, config=cfg
        )
        if with_workspace
        else None
    )
    with prepared_execution(
        source,
        weight,
        activation_mode="a16",
        out=out,
        workspace=ws,
        expected_m=m,
        config=cfg,
    ) as (_, plan):
        assert all(
            "flag" not in str(p.key[0]).lower()
            and p.key[0] in ("blockscaled.owned", "dense.alpha_one")
            for p in plan.memory_requirements().persistent
        )
        assert plan.prepared.state.tc_flags is None
        fl1 = blockscaled.allocate_persistent_flags(plan)
        fl2 = blockscaled.allocate_persistent_flags(plan)
        assert fl1 is not None and fl2 is not None
        assert fl1.data_ptr() != fl2.data_ptr()
        binding = blockscaled.bind(plan, source, weight, out=out, workspace=ws)
        assert binding.persistent_flags is not None
        assert binding.persistent_flags.data_ptr() != fl1.data_ptr()

        _forbid_zero_u32_async(monkeypatch)

        res_bind = binding.run()
        res_op = blockscaled.mm(
            source, weight, out=out, workspace=ws, flags=fl1, plan=plan
        )
        torch.cuda.synchronize(device)
        ref = source.float() @ decoded.T
        assert_close(res_bind, ref)
        assert_close(res_op, ref)
        if with_out:
            assert res_op.data_ptr() == out.data_ptr()
        assert int(fl1.sum().item()) == 0
        assert int(binding.persistent_flags.sum().item()) == 0

        if with_out and with_workspace:
            graph = torch.cuda.CUDAGraph()
            with kernel_resolution_guard("mxfp8 persistent flags capture"):
                with torch.cuda.graph(graph):
                    blockscaled.mm(
                        source, weight, out=out, workspace=ws, flags=fl1, plan=plan
                    )
                try:
                    for _ in range(12):
                        source.normal_(std=0.25)
                        ws.fill_(0xFF)
                        out.fill_(float("nan"))
                        graph.replay()
                        torch.cuda.synchronize(device)
                        assert_close(out, source.float() @ decoded.T)
                        assert int(fl1.sum().item()) == 0
                finally:
                    graph.reset()


def test_blockscaled_mxfp8_tc_gemv_rope_persistent_flags_zero_memset_gpu(
    monkeypatch: pytest.MonkeyPatch,
):
    """prepare_tc_gemv_rope reports tc_flags_bytes and replays bound/explicit flags with 0 zero_u32_async."""
    device = require_b12x()
    mxfp8_tc.compile_mxfp8_tc_gemv.cache_clear()
    mxfp8_tc.compile_mxfp8_tc_gemv_rope.cache_clear()

    torch.manual_seed(48301)
    m, n, k = 4, 1792, 5120
    weight, decoded, _ = make_weight("mxfp8", n, k)
    source = torch.randn((m, k), dtype=torch.bfloat16, device=device) * 0.25
    angles = torch.zeros((m, 64), dtype=torch.float32, device=device)
    angles[:, :32] = 1.0  # identity RoPE (cos=1, sin=0)
    out = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device=device)
    cfg = BlockscaledConfig(
        mode="a16",
        tile_m=16,
        tile_n=16,
        tile_k=64,
        split_k=5,
        mma_warps=4,
        a16_backend="tc_gemv",
    )
    ws = make_workspace(
        source, weight, activation_mode="a16", out=out, expected_m=m, config=cfg
    )
    with prepared_execution(
        source,
        weight,
        activation_mode="a16",
        out=out,
        workspace=ws,
        expected_m=m,
        config=cfg,
    ) as (_, plan):
        r_unbound = blockscaled.prepare_tc_gemv_rope(plan, head_dim=128, rope_dim=64)
        assert r_unbound is not None
        assert r_unbound.tc_flags is None
        assert r_unbound.tc_flags_bytes >= 128
        assert r_unbound.tc_flags_bytes % 4 == 0

        f1 = blockscaled.allocate_persistent_flags(plan)
        f2 = torch.zeros(
            r_unbound.tc_flags_bytes // 4, dtype=torch.uint32, device=device
        )
        assert f1 is not None
        assert f1.numel() * 4 == r_unbound.tc_flags_bytes
        assert f1.data_ptr() != f2.data_ptr()

        r1 = blockscaled.prepare_tc_gemv_rope(plan, head_dim=128, rope_dim=64, flags=f1)
        assert r1 is not None and r1.tc_flags is f1

        _forbid_zero_u32_async(monkeypatch)
        vals = weight.weight.values.view(torch.uint8)
        scales = weight.weight.scale_mma.view(torch.uint8)
        blockscaled.run_tc_gemv_rope(r1, source, vals, scales, out, angles, ws)
        torch.cuda.synchronize(device)
        assert_close(out, source.float() @ decoded.T)

        out.fill_(float("nan"))
        blockscaled.run_tc_gemv_rope(
            r_unbound, source, vals, scales, out, angles, ws, flags=f2
        )
        torch.cuda.synchronize(device)
        assert_close(out, source.float() @ decoded.T)
        assert int(f2.sum().item()) == 0

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            blockscaled.run_tc_gemv_rope(r1, source, vals, scales, out, angles, ws)
        try:
            for _ in range(10):
                source.normal_(std=0.25)
                ws.fill_(0xFF)
                out.fill_(float("nan"))
                graph.replay()
                torch.cuda.synchronize(device)
                assert_close(out, source.float() @ decoded.T)
                assert int(r1.tc_flags.sum().item()) == 0
        finally:
            graph.reset()


@pytest.mark.parametrize(
    "m,n,k,split_k,mma_warps,expected_eff_warps",
    [
        (4, 8192, 1280, 1, 8, 5),  # wq_b even cpw=4 (warps=5)
        (5, 8192, 1280, 1, 2, 2),  # wq_b even cpw=10 (warps=2)
        (5, 5120, 576, 1, 2, 1),  # SharedDown warps=1 (4 pairs + 1/9 L2-evict tail)
        (5, 5120, 576, 1, 4, 3),  # SharedDown warps=3 (L2-evict tail)
        (4, 1792, 5120, 5, 8, 8),  # QKV sk=5 cpw=2
        (5, 1152, 5120, 4, 8, 5),  # SharedGateUp sk=4 eff_warps=5 cpw=4
    ],
)
def test_mxfp8_tc_gemv_odd_warps_and_l2_evict_tail_parity_gpu(
    m: int,
    n: int,
    k: int,
    split_k: int,
    mma_warps: int,
    expected_eff_warps: int,
):
    """MXFP8 TC-GEMV warps=5, warps=1, sk=5, and L2-evict v4 tails match FP32 reference."""
    device = require_b12x()
    assert (
        mxfp8_tc.effective_mxfp8_tc_gemv_warps(k, split_k, mma_warps)
        == expected_eff_warps
    )
    torch.manual_seed(48400 + m * 13 + n + k + split_k + mma_warps)
    weight, decoded, _ = make_weight("mxfp8", n, k)
    source = torch.randn((m, k), dtype=torch.bfloat16, device=device) * 0.25
    out = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device=device)
    cfg = BlockscaledConfig(
        mode="a16",
        tile_m=16,
        tile_n=16,
        tile_k=64,
        split_k=split_k,
        mma_warps=mma_warps,
        a16_backend="tc_gemv",
    )
    ws = make_workspace(
        source, weight, activation_mode="a16", out=out, expected_m=m, config=cfg
    )
    with prepared_execution(
        source,
        weight,
        activation_mode="a16",
        out=out,
        workspace=ws,
        expected_m=m,
        config=cfg,
    ) as (_, plan):
        flags = blockscaled.allocate_persistent_flags(plan)
        blockscaled.mm(source, weight, out=out, workspace=ws, flags=flags, plan=plan)
        torch.cuda.synchronize(device)
        assert_close(out, source.float() @ decoded.T)
        if flags is not None:
            assert int(flags.sum().item()) == 0


@pytest.mark.parametrize("recipe", ["nvfp4", "mxfp4"])
@pytest.mark.parametrize("tile_n", [16, 32])
@pytest.mark.parametrize("m", [1, 4, 7, 8])
@pytest.mark.parametrize(
    "n,k,split_k", [(136, 2048, 1), (512, 5120, 1), (512, 4096, 2), (512, 4096, 8)]
)
def test_nvfp4_and_mxfp4_kwarp_pipelined_ck256_and_stg128_parity_gpu(
    monkeypatch: pytest.MonkeyPatch,
    recipe: str,
    tile_n: int,
    m: int,
    n: int,
    k: int,
    split_k: int,
):
    """Pipelined chunk_k=256 K-warp (n_tiles=1, 2) + STG.E.128 + persistent flags match FP32."""
    device = require_b12x()
    torch.manual_seed(48500 + m * 17 + n + k + tile_n + split_k)
    weight, decoded, _ = make_weight(recipe, n, k)
    source = torch.randn((m, k), dtype=torch.bfloat16, device=device) * 0.25
    out = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device=device)
    cfg = BlockscaledConfig(
        mode="a16",
        tile_m=16,
        tile_n=tile_n,
        tile_k=64,
        split_k=split_k,
        mma_warps=4,
        a16_backend="tc_gemv",
    )
    ws = make_workspace(
        source, weight, activation_mode="a16", out=out, expected_m=m, config=cfg
    )
    with prepared_execution(
        source,
        weight,
        activation_mode="a16",
        out=out,
        workspace=ws,
        expected_m=m,
        config=cfg,
    ) as (_, plan):
        flags = blockscaled.allocate_persistent_flags(plan)
        uses_dsmem = bool(
            getattr(plan.prepared.state.programs["gemm"], "use_dsmem", False)
        )
        if split_k > 1:
            if uses_dsmem:
                assert flags is None
            else:
                assert flags is not None
            _forbid_zero_u32_async(monkeypatch)
        blockscaled.mm(source, weight, out=out, workspace=ws, flags=flags, plan=plan)
        torch.cuda.synchronize(device)
        assert_close(out, source.float() @ decoded.T)
        if split_k > 1:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                blockscaled.mm(
                    source, weight, out=out, workspace=ws, flags=flags, plan=plan
                )
            try:
                for _ in range(8):
                    source.normal_(std=0.25)
                    if ws is not None:
                        ws.fill_(0xFF)
                    out.fill_(float("nan"))
                    graph.replay()
                    torch.cuda.synchronize(device)
                    assert_close(out, source.float() @ decoded.T)
                    if flags is not None:
                        assert int(flags.sum().item()) == 0
            finally:
                graph.reset()
