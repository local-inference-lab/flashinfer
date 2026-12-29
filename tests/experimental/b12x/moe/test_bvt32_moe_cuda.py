# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Pure-CuTeDSL SM120 BVT v3.2 MoE runtime and kernels."""

from __future__ import annotations

import pathlib

import pytest
import torch

from b12x.decode._tile_ar import validate_decode_geometry
from b12x.moe._shared.p8.bvt32.ops import BVT3_RATE_SB_BYTES, RATE_400_DUAL2
from b12x.moe._shared.p8.bvt32.runtime import (
    Bvt32NativeTPMoE,
    bvt32_capacity_scratch_nbytes,
    compile_bvt32_programs,
)
from b12x.moe.fused_moe.trellismx_p8 import (
    prepare_trellismx_bvt32_experts,
    trellismx_p8_attachment,
)


def _is_sm12x() -> bool:
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability()
    return major == 12


def _make_synthetic_bvt32_runtime(
    *,
    experts: int = 16,
    hidden: int = 512,
    inter: int = 256,
    topk: int = 4,
    device: torch.device,
    swiglu_limit: float = 10.0,
    use_pdl: bool = False,
) -> tuple[Bvt32NativeTPMoE, dict[str, str]]:
    """Build a compact multi-rate synthetic BVT v3.2 runtime covering all rates 0..8."""
    torch.manual_seed(1234)
    n_k128_w1 = hidden // 128
    n_n16_w1 = (2 * inter) // 16
    n_k128_w2 = inter // 128
    n_n16_w2 = hidden // 16

    rates = [e % 9 for e in range(experts)]
    w1_chunks, w2_chunks = [], []
    w1_offs, w2_offs = [], []
    c1, c2 = 0, 0
    for r in rates:
        sb = BVT3_RATE_SB_BYTES[r]
        nb1 = n_n16_w1 * n_k128_w1 * sb
        nb2 = n_n16_w2 * n_k128_w2 * sb
        w1_offs.append(c1)
        w2_offs.append(c2)
        w1_chunks.append(torch.randint(0, 256, (nb1,), dtype=torch.uint8))
        w2_chunks.append(torch.randint(0, 256, (nb2,), dtype=torch.uint8))
        c1 += nb1
        c2 += nb2

    tensors = {
        "w1_codes": torch.cat(w1_chunks),
        "w1_expert_offsets": torch.tensor(w1_offs, dtype=torch.int64),
        "w1_expert_rates": torch.tensor(rates, dtype=torch.uint8),
        "w1_row_scales": (torch.ones((experts, 2 * inter), dtype=torch.float16) * 0.05),
        "w2_codes": torch.cat(w2_chunks),
        "w2_expert_offsets": torch.tensor(w2_offs, dtype=torch.int64),
        "w2_expert_rates": torch.tensor(rates, dtype=torch.uint8),
        "w2_row_scales": (torch.ones((experts, hidden), dtype=torch.float16) * 0.05),
    }
    meta = {
        "schema": "bvt32-e2m1-tp2.v1",
        "apply_h128_in": "1",
        "apply_h128_mid": "1",
        "fuse_w2_h512": "0",
        "num_experts": str(experts),
        "hidden_size": str(hidden),
        "local_intermediate_size": str(inter),
        "tp_size": "2",
        "rank": "0",
        "layer": "0",
    }
    rt = Bvt32NativeTPMoE(
        tensors,
        meta,
        layer=0,
        tp_rank=0,
        world_size=2,
        device=device,
        topk=topk,
        hidden=hidden,
        intermediate=inter,
        swiglu_limit=swiglu_limit,
        use_pdl=use_pdl,
    )
    return rt, meta


def test_bvt32_pure_cutedsl_no_cuda_or_ctypes():
    pkg = pathlib.Path(Bvt32NativeTPMoE.__module__.replace(".", "/"))
    bvt_dir = (
        pathlib.Path(__file__).resolve().parents[4]
        / "flashinfer/experimental/b12x/moe/_shared/p8/bvt32"
    )
    assert bvt_dir.is_dir()
    for p in bvt_dir.iterdir():
        assert p.suffix not in (".cu", ".cuh", ".so", ".cpp", ".o"), (
            f"Unexpected non-CuTeDSL file: {p}"
        )
        if p.suffix == ".py":
            txt = p.read_text()
            assert "import ctypes" not in txt and "from ctypes" not in txt, (
                f"ctypes forbidden in {p.name}"
            )
            assert "load_inline" not in txt, f"load_inline forbidden in {p.name}"


def test_bvt32_decode_geometry_validation():
    validate_decode_geometry(
        backend="trellismx_p8",
        world_size=2,
        hidden_size=5120,
        inter_local=1152,
        experts=384,
        top_k=8,
        group_width=4096,
        local_groups=2,
        rank_dim=1024,
        shared_inter=1152,
        max_tokens=16,
        p8_input_mode="bvt32_h128",
        rp2_stride=0,
    )


def test_bvt32_static_bounds_and_check_owner_validation(monkeypatch):
    import b12x.moe._shared.p8.bvt32.runtime as bvt32_rt_mod
    from b12x.moe.fused_moe.trellismx_p8 import TrellisMxP8IncompatibleError

    monkeypatch.setattr(bvt32_rt_mod, "get_visible_sm_count", lambda _dev: 48)
    cpu = torch.device("cpu")

    def _minimal_tensors(experts: int = 8, hidden: int = 512, inter: int = 256):
        return {
            "w1_codes": torch.zeros((64,), dtype=torch.uint8),
            "w1_expert_offsets": torch.zeros((experts,), dtype=torch.int64),
            "w1_expert_rates": torch.zeros((experts,), dtype=torch.uint8),
            "w1_row_scales": torch.ones((experts, 2 * inter), dtype=torch.float16),
            "w2_codes": torch.zeros((64,), dtype=torch.uint8),
            "w2_expert_offsets": torch.zeros((experts,), dtype=torch.int64),
            "w2_expert_rates": torch.zeros((experts,), dtype=torch.uint8),
            "w2_row_scales": torch.ones((experts, hidden), dtype=torch.float16),
        }

    # Static SMEM & hardcoded swiglu_limit bounds must fail closed on invalid configurations.
    for kwargs, match in (
        (
            {"experts": 513, "hidden": 512, "inter": 256, "swiglu_limit": 10.0},
            "experts <= 512",
        ),
        (
            {"experts": 8, "hidden": 6144, "inter": 256, "swiglu_limit": 10.0},
            "hidden <= 5120",
        ),
        (
            {"experts": 8, "hidden": 768, "inter": 256, "swiglu_limit": 10.0},
            "hidden % 512 == 0",
        ),
        (
            {"experts": 8, "hidden": 512, "inter": 4224, "swiglu_limit": 10.0},
            "intermediate <= 4096",
        ),
        (
            {"experts": 8, "hidden": 512, "inter": 192, "swiglu_limit": 10.0},
            "intermediate % 128 == 0",
        ),
        (
            {"experts": 8, "hidden": 512, "inter": 256, "swiglu_limit": 7.0},
            "swiglu_limit=10.0",
        ),
    ):
        with pytest.raises(ValueError, match=match):
            Bvt32NativeTPMoE(
                _minimal_tensors(kwargs["experts"], kwargs["hidden"], kwargs["inter"]),
                {"num_experts": str(kwargs["experts"])},
                layer=0,
                tp_rank=0,
                world_size=2,
                device=cpu,
                topk=4,
                hidden=kwargs["hidden"],
                intermediate=kwargs["inter"],
                swiglu_limit=kwargs["swiglu_limit"],
            )

    # check_owner must NOT silently skip tensor-identity validation for BVT32 (is_v9_e2m1=True).
    rt = Bvt32NativeTPMoE(
        _minimal_tensors(8, 512, 256),
        {"num_experts": "8", "tp_size": "2", "rank": "0", "layer": "0"},
        layer=0,
        tp_rank=0,
        world_size=2,
        device=cpu,
        topk=4,
        hidden=512,
        intermediate=256,
        swiglu_limit=10.0,
    )
    experts_bundle = prepare_trellismx_bvt32_experts(
        rt, {"tp_size": "2", "rank": "0", "layer": "0"}, top_k=4
    )
    att = trellismx_p8_attachment(experts_bundle)
    assert att is not None
    # Mutating owner's w1_fp4 away from the attached prepared record must raise.
    bad_impl = experts_bundle._impl
    orig_w1 = bad_impl.w1_fp4
    object.__setattr__(bad_impl, "w1_fp4", torch.zeros_like(orig_w1))
    with pytest.raises(TrellisMxP8IncompatibleError, match="w1_fp4"):
        att.check_owner(bad_impl, bad_impl.representation.value)
    object.__setattr__(bad_impl, "w1_fp4", orig_w1)


def test_bvt32_compile_forwards_ordinal(monkeypatch):
    import b12x.moe._shared.p8.bvt32.runtime as bvt32_rt_mod

    seen: list[int] = []
    monkeypatch.setattr(
        bvt32_rt_mod,
        "_compile_bvt32_bundle",
        lambda *args, **kwargs: (seen.append(int(kwargs["ordinal"])), object())[1],
    )
    spec = bvt32_rt_mod.Bvt32ProgramSpec(
        experts=16, hidden=512, intermediate=256, topk=4, n_sms=48
    )
    compile_bvt32_programs(spec, 64, ordinal=3)
    assert seen == [3]


@pytest.mark.skipif(not _is_sm12x(), reason="Requires Blackwell SM120/SM121 GPU")
@pytest.mark.parametrize("use_pdl", [False, True])
def test_bvt32_pdl_and_regime2_vs_regime1_parity_cuda(use_pdl: bool):
    dev = torch.device("cuda:0")
    m_tokens = 192
    rt, _ = _make_synthetic_bvt32_runtime(device=dev, use_pdl=use_pdl)
    progs = compile_bvt32_programs(rt.program_spec, m_tokens, 0)
    rt.install_compiled_programs(progs, m_tokens, None)
    scratch = torch.empty(
        bvt32_capacity_scratch_nbytes(rt.program_spec, m_tokens),
        dtype=torch.uint8,
        device=dev,
    )

    torch.manual_seed(901 + int(use_pdl))
    x = torch.randn((m_tokens, 512), dtype=torch.bfloat16, device=dev) * 0.25
    topk_ids = torch.randint(0, 16, (m_tokens, 4), dtype=torch.int32, device=dev)
    topk_ids[0, 0] = RATE_400_DUAL2
    topk_ids[-1, -1] = -1
    topk_w = torch.softmax(
        torch.randn((m_tokens, 4), dtype=torch.float32, device=dev), dim=-1
    )
    topk_w[-1, -1] = 0.0

    out_r1 = torch.empty((m_tokens, 512), dtype=torch.bfloat16, device=dev)
    out_r2 = torch.empty((m_tokens, 512), dtype=torch.bfloat16, device=dev)
    rt._run_chunk(
        x,
        topk_ids,
        topk_w,
        out_r1,
        scratch=scratch,
        prepacked_input=False,
        per_route_out=False,
        force_regime=1,
    )
    rt._run_chunk(
        x,
        topk_ids,
        topk_w,
        out_r2,
        scratch=scratch,
        prepacked_input=False,
        per_route_out=False,
        force_regime=2,
    )
    torch.cuda.synchronize()
    assert torch.isfinite(out_r1).all() and torch.isfinite(out_r2).all()
    cos = torch.nn.functional.cosine_similarity(
        out_r1.float().flatten(), out_r2.float().flatten(), dim=0
    ).item()
    assert cos > 0.998, (
        f"Regime 2 vs Regime 1 cosine mismatch (use_pdl={use_pdl}): {cos}"
    )


@pytest.mark.skipif(not _is_sm12x(), reason="Requires Blackwell SM120/SM121 GPU")
@pytest.mark.parametrize("m_tokens", [1, 4, 8, 32, 128, 192])
def test_bvt32_all_regimes_and_invalid_routes_cuda(m_tokens: int):
    dev = torch.device("cuda:0")
    rt, meta = _make_synthetic_bvt32_runtime(device=dev)
    experts = prepare_trellismx_bvt32_experts(rt, meta, top_k=4)
    att = trellismx_p8_attachment(experts)
    assert att is not None and att.runtime is rt

    progs = compile_bvt32_programs(rt.program_spec, m_tokens, 0)
    rt.install_compiled_programs(progs, m_tokens, None)
    scratch = torch.empty(
        bvt32_capacity_scratch_nbytes(rt.program_spec, m_tokens),
        dtype=torch.uint8,
        device=dev,
    )

    views = rt.scratch_views(m_tokens, scratch)
    assert views["supports_prepacked_input"] is True
    assert views["p8_input_mode"] == "bvt32_h128"
    assert views["rp2_stride"] == 0
    assert views["fp16_route_output"] is True

    torch.manual_seed(77 + m_tokens)
    x = torch.randn((m_tokens, 512), dtype=torch.bfloat16, device=dev) * 0.25
    topk_ids = torch.randint(0, 16, (m_tokens, 4), dtype=torch.int32, device=dev)
    # Include R400_DUAL2 expert (8) and invalid -1 sentinel routes!
    topk_ids[0, 0] = RATE_400_DUAL2
    topk_ids[-1, -1] = -1
    topk_w = torch.softmax(
        torch.randn((m_tokens, 4), dtype=torch.float32, device=dev), dim=-1
    )
    topk_w[-1, -1] = 0.0

    out = torch.empty((m_tokens, 512), dtype=torch.bfloat16, device=dev)
    rt(x, topk_w, topk_ids, out, scratch=scratch)
    torch.cuda.synchronize()
    assert torch.isfinite(out).all(), f"Non-finite output at M={m_tokens}"
    assert out.float().abs().sum().item() > 0.0

    # Verify skip_zero_scatter=True (preinit-scatter shared-expert overlap contract):
    # output must accumulate (base + routed) rather than overwriting base!
    base = torch.randn((m_tokens, 512), dtype=torch.bfloat16, device=dev) * 0.5
    out_acc = base.clone()
    rt(x, topk_w, topk_ids, out_acc, scratch=scratch, skip_zero_scatter=True)
    torch.cuda.synchronize()
    expected = (base.float() + out.float()).to(torch.bfloat16)
    max_acc_err = (out_acc.float() - expected.float()).abs().max().item()
    assert max_acc_err <= 2e-2, (
        f"skip_zero_scatter accumulate mismatch at M={m_tokens}: max_err={max_acc_err}"
    )

    # Verify cross-regime consistency (Regime 0 vs Regime 1 at M=4)
    if m_tokens == 4:
        out_r0 = torch.empty_like(out)
        out_r1 = torch.empty_like(out)
        rt._run_chunk(
            x,
            topk_ids,
            topk_w,
            out_r0,
            scratch=scratch,
            prepacked_input=False,
            per_route_out=False,
            force_regime=0,
        )
        rt._run_chunk(
            x,
            topk_ids,
            topk_w,
            out_r1,
            scratch=scratch,
            prepacked_input=False,
            per_route_out=False,
            force_regime=1,
        )
        cos = torch.nn.functional.cosine_similarity(
            out_r0.float().flatten(), out_r1.float().flatten(), dim=0
        ).item()
        assert cos > 0.998, f"Regime 0 vs Regime 1 cosine mismatch: {cos}"


def test_bvt32_route_group_grid_policy():
    from b12x.moe._shared.p8.bvt32.kernels_decode import (
        _BVT32_ROUTE_GROUP_MAX_CTAS,
        _BVT32_ROUTE_GROUP_MAX_ZERO_CTAS,
        bvt32_route_group_grid_x,
    )

    assert _BVT32_ROUTE_GROUP_MAX_CTAS == 180
    assert _BVT32_ROUTE_GROUP_MAX_ZERO_CTAS == 179
    for m_tokens in (-1, 0, 1, 16, 64, 238, 239, 256, 512, 8192):
        assert bvt32_route_group_grid_x(m_tokens, 6, zero_invalid_routes=False) == 1
    assert bvt32_route_group_grid_x(-1, 6, zero_invalid_routes=True) == 1
    assert bvt32_route_group_grid_x(0, 6, zero_invalid_routes=True) == 1
    assert bvt32_route_group_grid_x(1, 1, zero_invalid_routes=True) == 2
    assert bvt32_route_group_grid_x(1, 6, zero_invalid_routes=True) == 2
    assert bvt32_route_group_grid_x(16, 6, zero_invalid_routes=True) == 13
    assert bvt32_route_group_grid_x(64, 6, zero_invalid_routes=True) == 49
    assert bvt32_route_group_grid_x(237, 6, zero_invalid_routes=True) == 179
    assert (
        bvt32_route_group_grid_x(238, 6, zero_invalid_routes=True)
        == _BVT32_ROUTE_GROUP_MAX_CTAS
    )
    assert (
        bvt32_route_group_grid_x(239, 6, zero_invalid_routes=True)
        == _BVT32_ROUTE_GROUP_MAX_CTAS
    )
    assert (
        bvt32_route_group_grid_x(256, 6, zero_invalid_routes=True)
        == _BVT32_ROUTE_GROUP_MAX_CTAS
    )
    assert (
        bvt32_route_group_grid_x(512, 6, zero_invalid_routes=True)
        == _BVT32_ROUTE_GROUP_MAX_CTAS
    )
    assert (
        bvt32_route_group_grid_x(8192, 6, zero_invalid_routes=True)
        == _BVT32_ROUTE_GROUP_MAX_CTAS
    )


@pytest.mark.skipif(not _is_sm12x(), reason="Requires Blackwell SM120/SM121 GPU")
@pytest.mark.parametrize("route_is_fp16", [True, False])
@pytest.mark.parametrize("tile_m_shift", [4, 6, 7])
@pytest.mark.parametrize("m_tokens", [0, 1, 16, 64, 256, 512])
def test_bvt32_route_group_invalid_zeroing_cuda(
    route_is_fp16: bool, tile_m_shift: int, m_tokens: int
):
    from cutlass.cutlass_dsl import Int32
    from b12x._lib.compiler import compile as b12x_compile
    from b12x._lib.utils.device import current_cuda_stream
    from b12x.moe._shared.p8.bvt32.kernels_decode import Bvt32RouteGroupKernel
    from b12x.moe._shared.p8.bvt32.runtime import _fake_ptrs, _ptr

    dev = torch.device("cuda:0")
    experts = 32
    topk = 6
    hidden = 512
    tile_m = 1 << tile_m_shift
    stream = current_cuda_stream()
    kern = Bvt32RouteGroupKernel(
        experts=experts,
        topk=topk,
        hidden=hidden,
        tile_m_shift=tile_m_shift,
        zero_invalid_routes=True,
        route_is_fp16=route_is_fp16,
        use_pdl=True,
    )
    prog = b12x_compile(
        kern,
        *_fake_ptrs(9),
        Int32(0),
        stream,
        options="--opt-level 3 --ptxas-options=--maxrregcount=64",
    )

    rates = torch.tensor(
        [1 if (e % 2 == 0) else 5 for e in range(experts)],
        dtype=torch.uint8,
        device=dev,
    )
    r_total = max(m_tokens * topk, 1)
    max_tiles = r_total + experts
    rt_dtype = torch.float16 if route_is_fp16 else torch.float32
    poison_val = 3.25

    for mode in ("mixed", "all_invalid", "all_valid"):
        if m_tokens == 0:
            topk_ids = torch.empty((0,), dtype=torch.int32, device=dev)
            routes_out = torch.full((1, hidden), poison_val, dtype=rt_dtype, device=dev)
        else:
            torch.manual_seed(1000 + m_tokens + tile_m_shift * 17)
            if mode == "all_invalid":
                topk_ids = torch.full(
                    (m_tokens * topk,), -1, dtype=torch.int32, device=dev
                )
            elif mode == "all_valid":
                topk_ids = torch.randint(
                    0, experts, (m_tokens * topk,), dtype=torch.int32, device=dev
                )
            else:
                topk_ids = torch.randint(
                    0, experts, (m_tokens * topk,), dtype=torch.int32, device=dev
                )
                topk_ids[::3] = -1
                topk_ids[1::7] = experts
                topk_ids[2::11] = experts + 5
            routes_out = torch.full(
                (m_tokens * topk, hidden), poison_val, dtype=rt_dtype, device=dev
            )

        d_sorted_tok = torch.full((r_total,), -99, dtype=torch.int32, device=dev)
        d_sorted_route = torch.full((r_total,), -99, dtype=torch.int32, device=dev)
        d_tile_eid = torch.full((max_tiles,), -99, dtype=torch.int32, device=dev)
        d_tile_off = torch.full((max_tiles,), -99, dtype=torch.int32, device=dev)
        d_tile_cnt = torch.full((max_tiles,), -99, dtype=torch.int32, device=dev)
        d_meta = torch.tensor([77, 88, 99], dtype=torch.int32, device=dev)

        prog(
            _ptr(topk_ids),
            _ptr(rates),
            _ptr(d_sorted_tok),
            _ptr(d_sorted_route),
            _ptr(d_tile_eid),
            _ptr(d_tile_off),
            _ptr(d_tile_cnt),
            _ptr(d_meta),
            _ptr(routes_out),
            Int32(m_tokens),
            stream,
        )
        torch.cuda.synchronize()

        meta = d_meta.cpu().tolist()
        assert meta[1] == 0 and meta[2] == 0
        ids_cpu = topk_ids.cpu().tolist()
        valid_mask = [0 <= eid < experts for eid in ids_cpu]
        expected_tiles = 0
        for e in range(experts):
            cnt_e = sum(1 for eid in ids_cpu if eid == e)
            if cnt_e > 0:
                expected_tiles += (cnt_e + tile_m - 1) // tile_m
        assert meta[0] == expected_tiles

        if m_tokens == 0:
            assert (routes_out == poison_val).all()
            continue

        rt_cpu = routes_out.cpu()
        for r, is_valid in enumerate(valid_mask):
            if is_valid:
                assert (rt_cpu[r] == poison_val).all()
            else:
                assert (rt_cpu[r] == 0).all()

        if expected_tiles > 0:
            teid = d_tile_eid[:expected_tiles].cpu().tolist()
            toff = d_tile_off[:expected_tiles].cpu().tolist()
            tcnt = d_tile_cnt[:expected_tiles].cpu().tolist()
            rates_cpu = rates.cpu().tolist()
            hi_flags = [1 if rates_cpu[e] >= 5 else 0 for e in teid]
            assert hi_flags == sorted(hi_flags, reverse=True)
            stok = d_sorted_tok[: sum(tcnt)].cpu().tolist()
            srt = d_sorted_route[: sum(tcnt)].cpu().tolist()
            seen_routes: list[int] = []
            for e, off, cnt in zip(teid, toff, tcnt):
                for j in range(cnt):
                    rr = srt[off + j]
                    assert stok[off + j] == rr // topk
                    assert ids_cpu[rr] == e
                    seen_routes.append(rr)
            assert sorted(seen_routes) == [r for r, v in enumerate(valid_mask) if v]
