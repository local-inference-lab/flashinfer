# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Repo-wide b12x AOT unbacked_sources + FunctionalTensorMode tracing contract tests."""

from __future__ import annotations

import ast
import pathlib
from types import SimpleNamespace

import pytest
import torch
from torch._dynamo.backends.common import aot_autograd
from torch._dynamo.source import ConstantSource
from torch._subclasses.fake_tensor import FakeTensorMode
from torch._subclasses.functional_tensor import FunctionalTensor, FunctionalTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv

from b12x.attention import fused_rope_nvfp4_kv, paged_kv_write, row_topk
from b12x.attention.fused_rope_nvfp4_kv import _ops as frk_ops
from b12x.attention.paged_kv_write import api as pkv_api
from b12x.attention.row_topk import api as rtk_api
from b12x.comm import peer_record_gather
from b12x.comm.peer_record_gather import api as pg_api
from b12x.moe import combine_norm
from b12x.moe.combine_norm import _ops as cn_ops
from b12x.preparation import _tracing
from b12x.sequence import mtp_feedback
from b12x.sequence.mtp_feedback import _kernels as mtp_kernels

# Matches flare ignition/preparation/aot.py unbacked_sources lifting Plan.handle.
_IGNITION_UNBACKED_SOURCES = (
    r".*\.(?:[A-Za-z0-9_]*handle|launch_order|"
    r"(?:[A-Za-z0-9_]*handles|plans|quantizers)\[\d+\])$"
)

# Relative paths under flashinfer/experimental/b12x allowed to defer SymInt handle
# migration to an independent in-flight PR (attention.varlen -> PR #794).
_UNMIGRATED_FAKE_HANDLE_ALLOWLIST = frozenset({"attention/varlen/api.py"})


class _PlanHolder:
    def __init__(self, plan):
        self.plan = plan
        self.handle = plan.handle


def _compile_with_unbacked_sources(expected_op: str, fn, *args) -> str:
    torch._dynamo.reset()
    captured: list[str] = []

    def fw_compiler(gm, example_inputs):
        del example_inputs
        captured.append(gm.code)
        return gm

    backend = aot_autograd(fw_compiler=fw_compiler)
    with torch.compiler.config.patch(unbacked_sources=_IGNITION_UNBACKED_SOURCES):
        compiled = torch.compile(fn, backend=backend, fullgraph=True, dynamic=False)
        compiled(*args)
    assert captured, f"{expected_op}: fw_compiler did not capture an FX graph"
    code = captured[0]
    assert expected_op in code, f"expected {expected_op} in captured graph:\n{code}"
    assert "u0" in code, (
        f"expected unbacked handle symbol u0 in captured graph:\n{code}"
    )
    return code


def test_tracing_helper_handles_concrete_hinted_unbacked_and_functional_tensors():
    # Allocate a throwaway plan first so plan.handle >= 2 (avoiding ShapeEnv 0/1 specialization).
    _ = paged_kv_write.plan(
        paged_kv_write.Caps(
            device="cuda:0",
            num_kv_heads=2,
            head_dim_k=32,
            head_dim_v=32,
            page_size=16,
            kv_dtype=torch.bfloat16,
        )
    )
    plan = paged_kv_write.plan(
        paged_kv_write.Caps(
            device="cuda:0",
            num_kv_heads=2,
            head_dim_k=32,
            head_dim_v=32,
            page_size=16,
            kv_dtype=torch.bfloat16,
        )
    )
    assert plan.handle >= 2
    assert (
        _tracing.resolve_fake_plan_handle(
            plan.handle, component_id="attention.paged_kv_write"
        )
        is plan
    )

    for bad_handle in (True, False, "123", None, 1.5):
        with pytest.raises(TypeError, match="handle"):
            _tracing.resolve_fake_plan_handle(
                bad_handle, component_id="attention.paged_kv_write"
            )

    with pytest.raises(ValueError, match="not attention.row_topk"):
        _tracing.resolve_fake_plan_handle(
            plan.handle, component_id="attention.row_topk"
        )

    with pytest.raises(RuntimeError, match="not prepared"):
        _tracing.resolve_fake_plan_handle(
            plan.handle,
            component_id="attention.paged_kv_write",
            require_prepared=True,
        )

    env = ShapeEnv()
    const_sym = env.create_symintnode(plan.handle, hint=plan.handle)
    assert (
        _tracing.resolve_fake_plan_handle(
            const_sym, component_id="attention.paged_kv_write"
        )
        is plan
    )
    hinted_sym = env.create_symintnode(
        env.create_symbol(plan.handle, source=ConstantSource("h")),
        hint=plan.handle,
    )
    assert isinstance(hinted_sym, torch.SymInt)
    assert (
        _tracing.resolve_fake_plan_handle(
            hinted_sym, component_id="attention.paged_kv_write"
        )
        is None
    )
    unbacked_sym = env.create_unbacked_symint()
    assert (
        _tracing.resolve_fake_plan_handle(
            unbacked_sym, component_id="attention.paged_kv_write"
        )
        is None
    )

    # FunctionalTensor wrapping FakeTensor unwraps to underlying FakeTensor storage.
    with FakeTensorMode():
        pool = torch.empty((128,), dtype=torch.uint8, device="cuda:0")
        a = pool.narrow(0, 0, 64)
        b = pool.narrow(0, 64, 64)
        with FunctionalTensorMode():
            fa = FunctionalTensor.to_functional(a)
            fb = FunctionalTensor.to_functional(b)
            assert _tracing.unwrap_tracing_tensor(fa) is a
            assert _tracing.is_fake_tensor(fa)
            assert _tracing.is_fake_or_meta_tensor(fa)
            assert _tracing.safe_data_ptr(fa) is None
            assert _tracing.safe_storage_offset(fa) == 0
            assert _tracing.safe_storage_offset(fb) == 64
            assert _tracing.is_alias_of(fa, fb)
            assert (
                _tracing.safe_untyped_storage(fa)._cdata
                == _tracing.safe_untyped_storage(fb)._cdata
            )

    # FunctionalTensor wrapping concrete real CPU tensor preserves real pointers/offsets.
    real_pool = torch.zeros((128,), dtype=torch.uint8)
    rfa = torch._to_functional_tensor(real_pool[:64])
    rfb = torch._to_functional_tensor(real_pool[64:])
    assert not _tracing.is_fake_tensor(rfa)
    assert not _tracing.is_fake_or_meta_tensor(rfa)
    assert _tracing.safe_data_ptr(rfa) == real_pool.data_ptr()
    assert _tracing.safe_data_ptr(rfb) == real_pool.data_ptr() + 64
    assert _tracing.safe_storage_offset(rfb) == 64
    assert _tracing.is_alias_of(rfa, rfb)

    # Meta tensor reports symbolic storage and safe_data_ptr() -> None.
    meta_t = torch.empty((16,), dtype=torch.uint8, device="meta")
    assert not _tracing.is_fake_tensor(meta_t)
    assert _tracing.is_fake_or_meta_tensor(meta_t)
    assert _tracing.safe_data_ptr(meta_t) is None


def test_all_six_b12x_op_families_trace_under_aot_unbacked_sources():
    # 1a. paged_kv_write (BF16)
    p_bf16 = paged_kv_write.plan(
        paged_kv_write.Caps(
            device="cuda:0",
            num_kv_heads=2,
            head_dim_k=32,
            head_dim_v=32,
            page_size=16,
            kv_dtype=torch.bfloat16,
        )
    )
    _compile_with_unbacked_sources(
        "b12x.paged_kv_write.default",
        lambda h, k, v, kc, vc, sm: paged_kv_write.run(
            h.plan, key=k, value=v, k_cache=kc, v_cache=vc, slot_mapping=sm
        ),
        _PlanHolder(p_bf16),
        torch.empty((4, 2, 32), dtype=torch.bfloat16, device="meta"),
        torch.empty((4, 2, 32), dtype=torch.bfloat16, device="meta"),
        torch.empty((2, 16, 2, 32), dtype=torch.bfloat16, device="meta"),
        torch.empty((2, 16, 2, 32), dtype=torch.bfloat16, device="meta"),
        torch.empty((4,), dtype=torch.int64, device="meta"),
    )

    # 1b. paged_kv_write_scaled (NVFP4)
    p_nv = paged_kv_write.plan(
        paged_kv_write.Caps(
            device="cuda:0",
            num_kv_heads=2,
            head_dim_k=32,
            head_dim_v=32,
            page_size=16,
            kv_dtype="nvfp4_4o6kv",
        )
    )
    _compile_with_unbacked_sources(
        "b12x.paged_kv_write_scaled.default",
        lambda h, k, v, kc, vc, ks, vs, sm: paged_kv_write.run(
            h.plan,
            key=k,
            value=v,
            k_cache=kc,
            v_cache=vc,
            k_scales=ks,
            v_scales=vs,
            slot_mapping=sm,
        ),
        _PlanHolder(p_nv),
        torch.empty((4, 2, 32), dtype=torch.bfloat16, device="meta"),
        torch.empty((4, 2, 32), dtype=torch.bfloat16, device="meta"),
        torch.empty((2, 16, 2, 16), dtype=torch.uint8, device="meta"),
        torch.empty((2, 16, 2, 16), dtype=torch.uint8, device="meta"),
        torch.empty((2, 16, 2, 2), dtype=torch.uint8, device="meta"),
        torch.empty((2, 16, 2, 2), dtype=torch.uint8, device="meta"),
        torch.empty((4,), dtype=torch.int64, device="meta"),
    )

    # 2. combine_norm
    p_cn = combine_norm.plan(
        combine_norm.Caps(
            device="cuda:0",
            hidden_size=16,
            top_k=2,
            has_shared_expert=False,
            has_residual=False,
            norm_dtype="fp32",
            norm_weight_dtype=torch.float32,
        )
    )
    _compile_with_unbacked_sources(
        "b12x.fused_moe_combine_residual_norm.default",
        lambda h, eo, idx, w, out, nw: combine_norm.run(
            h.plan, eo, idx, w, out, norm_weight=nw
        ),
        _PlanHolder(p_cn),
        torch.empty((6, 16), dtype=torch.bfloat16, device="meta"),
        torch.empty((3, 2), dtype=torch.int32, device="meta"),
        torch.empty((3, 2), dtype=torch.float32, device="meta"),
        torch.empty((3, 16), dtype=torch.bfloat16, device="meta"),
        torch.empty((16,), dtype=torch.float32, device="meta"),
    )

    # 3a. peer_record_gather
    q_g = peer_record_gather.PeerRecordGatherQuery(
        rows=2, topk=4, world_size=2, peer_records=8, record_bytes=64
    )
    p_g = peer_record_gather.plan(q_g, device="cuda:0")
    _compile_with_unbacked_sources(
        "b12x.peer_record_gather.default",
        lambda h, pb, ow, sl, ct, out: peer_record_gather.gather(
            h.plan, pb, ow, sl, ct, out
        ),
        _PlanHolder(p_g),
        torch.empty((2,), dtype=torch.int64, device="meta"),
        torch.empty((2, 4), dtype=torch.int32, device="meta"),
        torch.empty((2, 4), dtype=torch.int32, device="meta"),
        torch.empty((2,), dtype=torch.int32, device="meta"),
        torch.empty((2, 4, 64), dtype=torch.uint8, device="meta"),
    )

    # 3b. stage_interleaved_records
    q_s = peer_record_gather.InterleavedStageQuery(
        rows=2,
        topk=4,
        world_size=2,
        page_size=4,
        table_columns=2,
        peer_pages=4,
        capacity=8,
        record_bytes=32,
    )
    p_s = peer_record_gather.plan_interleaved_stage(q_s, device="cuda:0")
    _compile_with_unbacked_sources(
        "b12x.stage_interleaved_records.default",
        lambda h, pb, tb, end, tok, sl, ct, out: (
            peer_record_gather.stage_interleaved_records(
                h.plan, pb, tb, end, tok, sl, ct, out, first=True
            )
        ),
        _PlanHolder(p_s),
        torch.empty((2,), dtype=torch.int64, device="meta"),
        torch.empty((2,), dtype=torch.int32, device="meta"),
        torch.empty((1,), dtype=torch.int64, device="meta"),
        torch.empty((2, 4), dtype=torch.int32, device="meta"),
        torch.empty((2, 4), dtype=torch.int32, device="meta"),
        torch.empty((2,), dtype=torch.int32, device="meta"),
        torch.empty((8, 32), dtype=torch.uint8, device="meta"),
    )

    # 4. mtp_feedback
    p_mtp = mtp_feedback.plan(
        mtp_feedback.Caps(device="cuda:0", max_tokens=4, hidden_size=2048, streams=4)
    )
    scratch_bytes = mtp_feedback._impl._scratch_nbytes(
        max_tokens=4, streams=4, hidden_size=2048, dtype=torch.bfloat16
    )[-1]
    _compile_with_unbacked_sources(
        "b12x.mtp_feedback.default",
        lambda h, te, ms, tnw, snw, efw, hfw, sc, out: (
            mtp_feedback._kernels.run_mtp_feedback(
                te, ms, tnw, snw, efw, hfw, sc, out, eps=1e-6, plan=h.plan
            )
        ),
        _PlanHolder(p_mtp),
        torch.empty((2, 2048), dtype=torch.bfloat16, device="meta"),
        torch.empty((2, 4, 2048), dtype=torch.bfloat16, device="meta"),
        torch.empty((2048,), dtype=torch.bfloat16, device="meta"),
        torch.empty((4 * 2048,), dtype=torch.bfloat16, device="meta"),
        torch.empty((2048, 2048), dtype=torch.bfloat16, device="meta"),
        torch.empty((2048, 2048), dtype=torch.bfloat16, device="meta"),
        torch.empty((scratch_bytes,), dtype=torch.uint8, device="meta"),
        torch.empty((2, 4, 2048), dtype=torch.bfloat16, device="meta"),
    )

    # 5. fused_rope_nvfp4_kv
    p_frk = fused_rope_nvfp4_kv.plan(
        fused_rope_nvfp4_kv.Caps(
            device="cuda:0",
            num_q_heads=8,
            num_kv_heads=2,
            head_dim=128,
            rope_dim=64,
            page_size=64,
            has_qk_norm=True,
            norm_weight_bf16=True,
        )
    )
    _compile_with_unbacked_sources(
        "b12x.fused_rope_nvfp4_kv_write.default",
        lambda h, q, k, v, qo, kc, ks, vc, vs, sm, pos, inv, qnw, knw: (
            fused_rope_nvfp4_kv.run(
                h.plan,
                query=q,
                key=k,
                value=v,
                q_out=qo,
                k_cache=kc,
                k_scales=ks,
                v_cache=vc,
                v_scales=vs,
                slot_mapping=sm,
                positions=pos,
                inv_freq=inv,
                q_norm_weight=qnw,
                k_norm_weight=knw,
            )
        ),
        _PlanHolder(p_frk),
        torch.empty((4, 8, 128), dtype=torch.bfloat16, device="meta"),
        torch.empty((4, 2, 128), dtype=torch.bfloat16, device="meta"),
        torch.empty((4, 2, 128), dtype=torch.bfloat16, device="meta"),
        torch.empty((4, 8, 128), dtype=torch.bfloat16, device="meta"),
        torch.empty((4, 64, 2, 64), dtype=torch.uint8, device="meta"),
        torch.empty((4, 64, 2, 8), dtype=torch.uint8, device="meta"),
        torch.empty((4, 64, 2, 64), dtype=torch.uint8, device="meta"),
        torch.empty((4, 64, 2, 8), dtype=torch.uint8, device="meta"),
        torch.empty((4,), dtype=torch.int64, device="meta"),
        torch.empty((4,), dtype=torch.int64, device="meta"),
        torch.empty((32,), dtype=torch.float32, device="meta"),
        torch.empty((128,), dtype=torch.bfloat16, device="meta"),
        torch.empty((128,), dtype=torch.bfloat16, device="meta"),
    )

    # 6. row_topk
    p_rtk = row_topk.plan(
        row_topk.RowTopKQuery(rows=2, width=512, topk=512), device="cuda:0"
    )
    object.__setattr__(
        p_rtk,
        "_prepared",
        SimpleNamespace(closed=False, device=SimpleNamespace(ordinal=0)),
    )
    _compile_with_unbacked_sources(
        "b12x.row_topk.default",
        lambda h, sc, ln, gt, ov, oi: row_topk.topk(h.plan, sc, ln, gt, ov, oi),
        _PlanHolder(p_rtk),
        torch.empty((2, 512), dtype=torch.float32, device="meta"),
        torch.empty((2,), dtype=torch.int32, device="meta"),
        torch.empty((2, 512), dtype=torch.int32, device="meta"),
        torch.empty((2, 512), dtype=torch.float32, device="meta"),
        torch.empty((2, 512), dtype=torch.int32, device="meta"),
    )


def test_functional_tensor_mode_preserves_aliasing_and_unbacked_handle_contracts():
    shape_env = ShapeEnv()
    with FakeTensorMode(shape_env=shape_env):
        u_handle = shape_env.create_unbacked_symint()

        # 1. combine_norm: FunctionalTensorMode catches pooled overlap and admits disjoint slices.
        cn_pool = torch.empty((9, 16), dtype=torch.bfloat16, device="cuda:0")
        cn_idx = torch.empty((3, 2), dtype=torch.int32, device="cuda:0")
        cn_w = torch.empty((3, 2), dtype=torch.float32, device="cuda:0")
        cn_nw = torch.empty((16,), dtype=torch.float32, device="cuda:0")
        with FunctionalTensorMode():
            f_exp = FunctionalTensor.to_functional(cn_pool.narrow(0, 0, 6))
            f_out_ok = FunctionalTensor.to_functional(cn_pool.narrow(0, 6, 3))
            f_out_bad = FunctionalTensor.to_functional(cn_pool.narrow(0, 3, 3))
            f_idx = FunctionalTensor.to_functional(cn_idx)
            f_w = FunctionalTensor.to_functional(cn_w)
            f_nw = FunctionalTensor.to_functional(cn_nw)
            cn_ops._fused_moe_combine_residual_norm_fake(
                u_handle, f_exp, f_idx, f_w, f_out_ok, None, None, f_nw, 1e-6
            )
            torch.ops.b12x.fused_moe_combine_residual_norm(
                u_handle, f_exp, f_idx, f_w, f_out_ok, None, None, f_nw, 1e-6
            )
            with pytest.raises(ValueError, match="overlap"):
                cn_ops._fused_moe_combine_residual_norm_fake(
                    u_handle, f_exp, f_idx, f_w, f_out_bad, None, None, f_nw, 1e-6
                )

        # 2. peer_record_gather + stage_interleaved_records under FunctionalTensorMode.
        pg_pool = torch.empty((1024,), dtype=torch.uint8, device="cuda:0")
        pg_bases = torch.empty((2,), dtype=torch.int64, device="cuda:0")
        pg_slots = torch.empty((2, 4), dtype=torch.int32, device="cuda:0")
        pg_counts = torch.empty((2,), dtype=torch.int32, device="cuda:0")
        pg_table = torch.empty((2,), dtype=torch.int32, device="cuda:0")
        pg_end = torch.empty((1,), dtype=torch.int64, device="cuda:0")
        with FunctionalTensorMode():
            f_owners = FunctionalTensor.to_functional(
                pg_pool.narrow(0, 0, 32).view(torch.int32).view(2, 4)
            )
            f_out_ok = FunctionalTensor.to_functional(
                pg_pool.narrow(0, 64, 512).view(2, 4, 64)
            )
            f_out_bad = FunctionalTensor.to_functional(
                pg_pool.narrow(0, 16, 512).view(2, 4, 64)
            )
            f_bases = FunctionalTensor.to_functional(pg_bases)
            f_slots = FunctionalTensor.to_functional(pg_slots)
            f_counts = FunctionalTensor.to_functional(pg_counts)
            pg_api._fake(u_handle, f_bases, f_owners, f_slots, f_counts, f_out_ok)
            torch.ops.b12x.peer_record_gather(
                u_handle, f_bases, f_owners, f_slots, f_counts, f_out_ok
            )
            with pytest.raises(ValueError, match="overlap"):
                pg_api._fake(u_handle, f_bases, f_owners, f_slots, f_counts, f_out_bad)

            f_table = FunctionalTensor.to_functional(pg_table)
            f_end = FunctionalTensor.to_functional(pg_end)
            f_stage_ok = FunctionalTensor.to_functional(
                pg_pool.narrow(0, 64, 256).view(8, 32)
            )
            f_stage_bad = FunctionalTensor.to_functional(
                pg_pool.narrow(0, 0, 256).view(8, 32)
            )
            pg_api._fake_stage(
                u_handle,
                f_bases,
                f_table,
                f_end,
                f_owners,
                f_slots,
                f_counts,
                f_stage_ok,
                True,
            )
            torch.ops.b12x.stage_interleaved_records(
                u_handle,
                f_bases,
                f_table,
                f_end,
                f_owners,
                f_slots,
                f_counts,
                f_stage_ok,
                True,
            )
            with pytest.raises(ValueError, match="overlap"):
                pg_api._fake_stage(
                    u_handle,
                    f_bases,
                    f_table,
                    f_end,
                    f_owners,
                    f_slots,
                    f_counts,
                    f_stage_bad,
                    True,
                )

        # 3. row_topk under FunctionalTensorMode with pooled outputs.
        rtk_pool = torch.empty((2048,), dtype=torch.float32, device="cuda:0")
        rtk_scores = torch.empty((2, 512), dtype=torch.float32, device="cuda:0")
        rtk_lengths = torch.empty((2,), dtype=torch.int32, device="cuda:0")
        rtk_gather = torch.empty((2, 512), dtype=torch.int32, device="cuda:0")
        with FunctionalTensorMode():
            f_v = FunctionalTensor.to_functional(
                rtk_pool.narrow(0, 0, 1024).view(2, 512)
            )
            f_i_ok = FunctionalTensor.to_functional(
                rtk_pool.narrow(0, 1024, 1024).view(torch.int32).view(2, 512)
            )
            f_i_bad = FunctionalTensor.to_functional(
                rtk_pool.narrow(0, 512, 1024).view(torch.int32).view(2, 512)
            )
            f_sc = FunctionalTensor.to_functional(rtk_scores)
            f_ln = FunctionalTensor.to_functional(rtk_lengths)
            f_gt = FunctionalTensor.to_functional(rtk_gather)
            rtk_api._fake(u_handle, f_sc, f_ln, f_gt, f_v, f_i_ok)
            with pytest.raises(ValueError, match="overlap"):
                rtk_api._fake(u_handle, f_sc, f_ln, f_gt, f_v, f_i_bad)
            torch.ops.b12x.row_topk(u_handle, f_sc, f_ln, f_gt, f_v, f_i_ok)

        # 4. paged_kv_write + paged_kv_write_scaled + fused_rope_nvfp4_kv + mtp_feedback
        # under FunctionalTensorMode with unbacked SymInt handle.
        k_t = torch.empty((4, 2, 32), dtype=torch.bfloat16, device="cuda:0")
        v_t = torch.empty((4, 2, 32), dtype=torch.bfloat16, device="cuda:0")
        kc_t = torch.empty((2, 16, 2, 32), dtype=torch.bfloat16, device="cuda:0")
        vc_t = torch.empty((2, 16, 2, 32), dtype=torch.bfloat16, device="cuda:0")
        sm_t = torch.empty((4,), dtype=torch.int64, device="cuda:0")
        with FunctionalTensorMode():
            pkv_api._write_fake(
                u_handle,
                FunctionalTensor.to_functional(k_t),
                FunctionalTensor.to_functional(v_t),
                FunctionalTensor.to_functional(kc_t),
                FunctionalTensor.to_functional(vc_t),
                FunctionalTensor.to_functional(sm_t),
                None,
                None,
                None,
            )
            torch.ops.b12x.paged_kv_write(
                u_handle,
                FunctionalTensor.to_functional(k_t),
                FunctionalTensor.to_functional(v_t),
                FunctionalTensor.to_functional(kc_t),
                FunctionalTensor.to_functional(vc_t),
                FunctionalTensor.to_functional(sm_t),
                None,
                None,
                None,
            )

        nv_kc = torch.empty((2, 16, 2, 16), dtype=torch.uint8, device="cuda:0")
        nv_vc = torch.empty((2, 16, 2, 16), dtype=torch.uint8, device="cuda:0")
        nv_ks = torch.empty((2, 16, 2, 2), dtype=torch.uint8, device="cuda:0")
        nv_vs = torch.empty((2, 16, 2, 2), dtype=torch.uint8, device="cuda:0")
        with FunctionalTensorMode():
            pkv_api._write_scaled_fake(
                u_handle,
                FunctionalTensor.to_functional(k_t),
                FunctionalTensor.to_functional(v_t),
                FunctionalTensor.to_functional(nv_kc),
                FunctionalTensor.to_functional(nv_ks),
                FunctionalTensor.to_functional(nv_vc),
                FunctionalTensor.to_functional(nv_vs),
                FunctionalTensor.to_functional(sm_t),
            )
            torch.ops.b12x.paged_kv_write_scaled(
                u_handle,
                FunctionalTensor.to_functional(k_t),
                FunctionalTensor.to_functional(v_t),
                FunctionalTensor.to_functional(nv_kc),
                FunctionalTensor.to_functional(nv_ks),
                FunctionalTensor.to_functional(nv_vc),
                FunctionalTensor.to_functional(nv_vs),
                FunctionalTensor.to_functional(sm_t),
            )

        mtp_te = torch.empty((2, 2048), dtype=torch.bfloat16, device="cuda:0")
        mtp_ms = torch.empty((2, 4, 2048), dtype=torch.bfloat16, device="cuda:0")
        mtp_tnw = torch.empty((2048,), dtype=torch.bfloat16, device="cuda:0")
        mtp_snw = torch.empty((4 * 2048,), dtype=torch.bfloat16, device="cuda:0")
        mtp_fc = torch.empty((2048, 2048), dtype=torch.bfloat16, device="cuda:0")
        mtp_sc = torch.empty((4096,), dtype=torch.uint8, device="cuda:0")
        mtp_out = torch.empty((2, 4, 2048), dtype=torch.bfloat16, device="cuda:0")
        with FunctionalTensorMode():
            mtp_kernels._mtp_feedback_fake(
                FunctionalTensor.to_functional(mtp_te),
                FunctionalTensor.to_functional(mtp_ms),
                FunctionalTensor.to_functional(mtp_tnw),
                FunctionalTensor.to_functional(mtp_snw),
                FunctionalTensor.to_functional(mtp_fc),
                FunctionalTensor.to_functional(mtp_fc),
                FunctionalTensor.to_functional(mtp_sc),
                FunctionalTensor.to_functional(mtp_out),
                1e-6,
                u_handle,
            )
            torch.ops.b12x.mtp_feedback(
                FunctionalTensor.to_functional(mtp_te),
                FunctionalTensor.to_functional(mtp_ms),
                FunctionalTensor.to_functional(mtp_tnw),
                FunctionalTensor.to_functional(mtp_snw),
                FunctionalTensor.to_functional(mtp_fc),
                FunctionalTensor.to_functional(mtp_fc),
                FunctionalTensor.to_functional(mtp_sc),
                FunctionalTensor.to_functional(mtp_out),
                1e-6,
                u_handle,
            )

        frk_q = torch.empty((4, 8, 128), dtype=torch.bfloat16, device="cuda:0")
        frk_k = torch.empty((4, 2, 128), dtype=torch.bfloat16, device="cuda:0")
        frk_v = torch.empty((4, 2, 128), dtype=torch.bfloat16, device="cuda:0")
        frk_qo = torch.empty((4, 8, 128), dtype=torch.bfloat16, device="cuda:0")
        frk_kc = torch.empty((4, 64, 2, 64), dtype=torch.uint8, device="cuda:0")
        frk_ks = torch.empty((4, 64, 2, 8), dtype=torch.uint8, device="cuda:0")
        frk_vc = torch.empty((4, 64, 2, 64), dtype=torch.uint8, device="cuda:0")
        frk_vs = torch.empty((4, 64, 2, 8), dtype=torch.uint8, device="cuda:0")
        frk_sm = torch.empty((4,), dtype=torch.int64, device="cuda:0")
        frk_pos = torch.empty((4,), dtype=torch.int64, device="cuda:0")
        frk_inv = torch.empty((32,), dtype=torch.float32, device="cuda:0")
        frk_qnw = torch.empty((128,), dtype=torch.bfloat16, device="cuda:0")
        frk_knw = torch.empty((128,), dtype=torch.bfloat16, device="cuda:0")
        with FunctionalTensorMode():
            frk_ops._fused_rope_nvfp4_kv_write_fake(
                u_handle,
                FunctionalTensor.to_functional(frk_q),
                FunctionalTensor.to_functional(frk_k),
                FunctionalTensor.to_functional(frk_v),
                FunctionalTensor.to_functional(frk_qo),
                FunctionalTensor.to_functional(frk_kc),
                FunctionalTensor.to_functional(frk_ks),
                FunctionalTensor.to_functional(frk_vc),
                FunctionalTensor.to_functional(frk_vs),
                FunctionalTensor.to_functional(frk_sm),
                FunctionalTensor.to_functional(frk_pos),
                FunctionalTensor.to_functional(frk_inv),
                FunctionalTensor.to_functional(frk_qnw),
                FunctionalTensor.to_functional(frk_knw),
                1e-6,
                1.0,
            )
            torch.ops.b12x.fused_rope_nvfp4_kv_write(
                u_handle,
                FunctionalTensor.to_functional(frk_q),
                FunctionalTensor.to_functional(frk_k),
                FunctionalTensor.to_functional(frk_v),
                FunctionalTensor.to_functional(frk_qo),
                FunctionalTensor.to_functional(frk_kc),
                FunctionalTensor.to_functional(frk_ks),
                FunctionalTensor.to_functional(frk_vc),
                FunctionalTensor.to_functional(frk_vs),
                FunctionalTensor.to_functional(frk_sm),
                FunctionalTensor.to_functional(frk_pos),
                FunctionalTensor.to_functional(frk_inv),
                FunctionalTensor.to_functional(frk_qnw),
                FunctionalTensor.to_functional(frk_knw),
                1e-6,
                1.0,
            )


def test_repo_wide_b12x_register_fake_never_concretizes_unbacked_plan_handles():
    """AST guard ensuring every b12x register_fake guards or delegates SymInt plan handles."""
    b12x_root = (
        pathlib.Path(__file__).resolve().parents[3]
        / "flashinfer"
        / "experimental"
        / "b12x"
    )
    assert b12x_root.is_dir()

    violations: list[str] = []
    for path in sorted(b12x_root.rglob("*.py")):
        rel = path.relative_to(b12x_root).as_posix()
        if rel in _UNMIGRATED_FAKE_HANDLE_ALLOWLIST:
            continue
        source = path.read_text(encoding="utf-8")
        if "register_fake" not in source:
            continue
        tree = ast.parse(source, filename=str(path))
        top_funcs = {
            node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)
        }

        def _uses_unguarded_plan_from_handle(fn_node: ast.FunctionDef) -> bool:
            src_seg = ast.get_source_segment(source, fn_node) or ""
            if "plan_from_handle(" not in src_seg:
                return False
            if "resolve_fake_plan_handle(" in src_seg:
                return False
            if "torch.SymInt" in src_seg or "SymInt" in src_seg:
                return False
            return True

        for fn_node in top_funcs.values():
            is_fake = any(
                (isinstance(d, ast.Attribute) and d.attr == "register_fake")
                or (
                    isinstance(d, ast.Call)
                    and isinstance(d.func, ast.Attribute)
                    and d.func.attr == "register_fake"
                )
                for d in fn_node.decorator_list
            )
            if not is_fake:
                continue
            if _uses_unguarded_plan_from_handle(fn_node):
                violations.append(
                    f"{rel}:{fn_node.lineno} {fn_node.name} calls plan_from_handle without SymInt guard"
                )
            for sub in ast.walk(fn_node):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name):
                    callee = top_funcs.get(sub.func.id)
                    if callee is not None and _uses_unguarded_plan_from_handle(callee):
                        violations.append(
                            f"{rel}:{callee.lineno} {callee.name} (called from {fn_node.name}) "
                            "calls plan_from_handle without SymInt guard"
                        )

    assert not violations, (
        "Found b12x register_fake handlers that concretize plan handles without "
        "resolve_fake_plan_handle / torch.SymInt gating:\n" + "\n".join(violations)
    )
