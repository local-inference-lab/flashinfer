"""Regression tests for eager program loading during GEMM backend materialization."""

from __future__ import annotations

import torch

from b12x.gemm import bf16_vocab_projection as bvp
from b12x.gemm import block_fp8_linear as bfp8
from b12x.gemm import mla_query_projection as mqp
from b12x.gemm import wo_projection as wo
from b12x.gemm._tuning import DenseGemmConfig
from b12x.gemm.mla_query_projection._tuning import ProjectionQuery
from b12x.gemm.wo_projection._tuning import WoProjectionConfig
from b12x.preparation import PreparationSession, PreparedCall

from ..conftest import require_b12x


def test_bf16_vocab_projection_frozen_capture_without_prime() -> None:
    device = require_b12x()
    torch.manual_seed(101)
    x = torch.randn(1, 512, device=device, dtype=torch.bfloat16)
    w = torch.randn(256, 512, device=device, dtype=torch.bfloat16)
    caps = bvp.Caps(device=device, max_tokens=1, in_features=512, out_features=256)
    p0 = bvp.plan(caps)
    with PreparationSession(
        device=device, autotune=False, compile_workers=0, prime=False
    ) as probe:
        triton_cfg = next(
            c
            for _, c in bvp._tuning.TUNING.choices(p0.query, probe.device.identity)
            if c.backend == "triton"
        )
    p = bvp.plan(caps, override=triton_cfg)
    with PreparationSession(
        device=device, autotune=False, compile_workers=0, prime=False
    ) as session:
        captured = {}

        def prepare(state):
            captured["run"] = lambda: state.run(x, w)
            return PreparedCall(run=captured["run"])

        with session.prepare((p.request(name="bvp", prepare_call=prepare),)):
            session.freeze()
            graph = torch.cuda.CUDAGraph()
            try:
                with session.capture(), torch.cuda.graph(graph):
                    out = captured["run"]()
                out.fill_(float("nan"))
                graph.replay()
                torch.cuda.synchronize()
                expected = torch.nn.functional.linear(x, w)
                torch.testing.assert_close(out, expected, rtol=1e-2, atol=2e-1)
            finally:
                graph.reset()


def test_mla_query_projection_bf16_frozen_capture_without_prime() -> None:
    device = require_b12x()
    torch.manual_seed(102)
    heads, m = 16, 4
    q_nope = torch.randn(heads, m, 192, device=device, dtype=torch.bfloat16) / 8
    w_kc = torch.randn(heads, 192, 512, device=device, dtype=torch.bfloat16) / 16
    q_pe = torch.randn(m, heads, 64, device=device, dtype=torch.bfloat16) / 8
    out = torch.empty(m, heads, 576, device=device, dtype=torch.bfloat16)
    p = mqp.plan(
        ProjectionQuery(
            heads=heads,
            max_rows=m,
            weight_format="bf16",
            output_dtype="bfloat16",
            b_major="n",
            sf_axis="n",
        )
    )
    with PreparationSession(
        device=device, autotune=False, compile_workers=0, prime=False
    ) as session:
        captured = {}

        def prepare(state):
            captured["run"] = lambda: state.run(q_nope, w_kc, q_pe, out=out)
            return PreparedCall(run=captured["run"])

        with session.prepare((p.request(name="mqp", prepare_call=prepare),)):
            session.freeze()
            graph = torch.cuda.CUDAGraph()
            try:
                with session.capture(), torch.cuda.graph(graph):
                    captured["run"]()
                out.fill_(float("nan"))
                graph.replay()
                torch.cuda.synchronize()
                ref_nope = torch.bmm(q_nope.float(), w_kc.float()).transpose(0, 1)
                expected = torch.cat([ref_nope, q_pe.float()], dim=-1).to(
                    torch.bfloat16
                )
                torch.testing.assert_close(out, expected, rtol=2e-2, atol=2e-2)
            finally:
                graph.reset()


def test_wo_projection_mxfp8_frozen_capture_without_prime() -> None:
    device = require_b12x()
    torch.manual_seed(103)
    groups, width, rank, hidden, m = 2, 4096, 1024, 5120, 4
    src = torch.randn(m, groups, width, device=device, dtype=torch.bfloat16) / 8
    sa = torch.exp2(
        torch.randint(
            -2, 3, (groups * rank // 128, width // 128), device=device
        ).float()
    )
    sb = torch.exp2(
        torch.randint(
            -2, 3, (hidden // 128, groups * rank // 128), device=device
        ).float()
    )
    weights = wo.pack_weights(
        (torch.randn(groups * rank, width, device=device) / width**0.5).to(
            torch.float8_e4m3fn
        ),
        sa,
        (torch.randn(hidden, groups * rank, device=device) / (groups * rank) ** 0.5).to(
            torch.float8_e4m3fn
        ),
        sb,
        groups=groups,
        group_width=width,
        rank=rank,
        hidden=hidden,
    )
    out = torch.empty(m, hidden, device=device, dtype=torch.bfloat16)
    caps = wo.Caps(
        device=device,
        max_tokens=m,
        groups=groups,
        group_width=width,
        rank=rank,
        hidden=hidden,
    )
    p = wo.plan(caps, override=WoProjectionConfig(backend="mxfp8", decode_tile_n=0))
    with PreparationSession(
        device=device, autotune=False, compile_workers=0, prime=False
    ) as session:
        captured = {}

        def prepare(state):
            sc = tuple(
                torch.empty(s.shape, dtype=s.dtype, device=device)
                for s in state.scratch_specs()
            )
            binding = state.bind(scratch=sc, source_tgd=src, weights=weights, out=out)
            captured["run"] = lambda: state.run(binding)
            return PreparedCall(run=captured["run"], owners=(sc, binding))

        with session.prepare((p.request(name="wo", prepare_call=prepare),)):
            session.freeze()
            graph = torch.cuda.CUDAGraph()
            try:
                with session.capture(), torch.cuda.graph(graph):
                    captured["run"]()
                out.fill_(float("nan"))
                graph.replay()
                torch.cuda.synchronize()
                replayed = out.clone()
                out.fill_(float("nan"))
                captured["run"]()
                torch.cuda.synchronize()
                assert torch.isfinite(replayed).all()
                assert torch.count_nonzero(replayed) > 0
                torch.testing.assert_close(replayed, out, rtol=0.0, atol=0.0)
            finally:
                graph.reset()


def test_block_fp8_linear_split_k_frozen_capture_without_prime(monkeypatch) -> None:
    from b12x._lib.dense_gemm import config as dense_config
    from b12x._lib.dense_gemm import preparation as dense_prep

    device = require_b12x()
    monkeypatch.setattr(dense_config, "_B12X_DENSE_SPLITK_TURBO", False)
    monkeypatch.setattr(dense_prep, "_B12X_DENSE_SPLITK_TURBO", False)
    torch.manual_seed(104)
    m, n, k = 4, 256, 512
    x = torch.randn(m, k, device=device, dtype=torch.bfloat16) / 4
    w = (torch.randn(n, k, device=device, dtype=torch.bfloat16) / 16).to(
        torch.float8_e4m3fn
    )
    ws = torch.ones((n // 128, k // 128), device=device, dtype=torch.float32)
    packed = bfp8.pack_weight(w, ws)
    out = torch.empty(m, n, 1, device=device, dtype=torch.bfloat16)
    caps = bfp8.Caps(
        device=device,
        max_tokens=m,
        in_features=k,
        out_features=n,
        source_dtype=torch.bfloat16,
        output_dtype=torch.bfloat16,
    )
    p = bfp8.plan(
        caps,
        override=DenseGemmConfig(
            backend="cutedsl",
            tile_m=16,
            tile_n=64,
            tile_k=128,
            load_path="tma",
            swap_ab=False,
            split_k_slices=2,
            large_m_unroll=False,
            target_occupancy=None,
            programmatic_serialization=False,
            evict_first=False,
        ),
    )
    with PreparationSession(
        device=device, autotune=False, compile_workers=0, prime=False
    ) as session:
        captured = {}

        def prepare(state):
            assert state.dense.reduction is not None
            sc = tuple(
                torch.empty(s.shape, dtype=s.dtype, device=device)
                for s in state.scratch.scratch_specs()
            )
            binding = state.bind(
                scratch=sc, source=x, packed_weight=packed, output=out, bias=None
            )
            captured["run"] = lambda: state.run_binding(binding)
            return PreparedCall(run=captured["run"], owners=(sc, binding))

        with session.prepare((p.request(name="bfp8", prepare_call=prepare),)):
            session.freeze()
            graph = torch.cuda.CUDAGraph()
            try:
                with session.capture(), torch.cuda.graph(graph):
                    captured["run"]()
                out.fill_(float("nan"))
                graph.replay()
                torch.cuda.synchronize()
                expected = (x.float() @ w.float().T).to(torch.bfloat16).unsqueeze(-1)
                torch.testing.assert_close(out, expected, rtol=3e-2, atol=3e-2)
            finally:
                graph.reset()
