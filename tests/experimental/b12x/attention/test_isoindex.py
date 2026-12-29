# SPDX-FileCopyrightText: Copyright (c) 2026 Antonio Fiumano (@repne, https://github.com/repne/isoindex)
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract, tuning, and SM120/SM121 CUDA recall/parity tests for b12x.attention.isoindex."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest
import torch

from b12x.attention.isoindex._preparation import IsoIndexPagedPool
from b12x.attention.isoindex._tuning import (
    D_IDX,
    ISOINDEX_TUNING,
    LSB_BITS,
    PAGE_SIZE_GROUPS,
    IsoIndexConfig,
    IsoIndexQuery,
    bytes_per_page,
    default_config,
    plane_specs,
    resolve_ctas,
    validate_config,
    validate_query,
)
from b12x.attention.isoindex.reference import (
    IsoIndexGauge,
    compute_nested_tables,
    exact_relu_index_scores,
    fit_centered_bures_gauge,
)
from b12x.preparation import DeviceIdentity


def _cuda_enabled() -> bool:
    return (
        os.environ.get("FLARE_RUN_CUDA_TESTS") == "1"
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability()[0] >= 12
    )


def _fake_device(sm_count: int, cc: tuple[int, int] = (12, 1)) -> DeviceIdentity:
    return DeviceIdentity(
        vendor="nvidia",
        compute_capability=cc,
        sm_count=sm_count,
        product_name=f"Synthetic SM{cc[0]}{cc[1]} ({sm_count} SMs)",
    )


def test_isoindex_lazy_import_without_cutlass():
    script = """
import builtins

orig_import = builtins.__import__
def guard(name, *args, **kwargs):
    if name == "cutlass" or name.startswith("cutlass."):
        raise ImportError("cutlass blocked in CPU-only import test")
    return orig_import(name, *args, **kwargs)

builtins.__import__ = guard
import b12x.attention.isoindex as ii
import b12x.attention.isoindex._tuning as iit
import b12x.attention.isoindex.reference as iir
assert ii.META.qualname == "attention.isoindex"
assert iit.ISOINDEX_TUNING.component_id == "attention.isoindex"
assert callable(iir.fit_centered_bures_gauge)
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (proc.stderr, proc.stdout)


@pytest.mark.parametrize("sm_count", [40, 44, 48, 170, 188])
@pytest.mark.parametrize("lsb_bits", LSB_BITS)
@pytest.mark.parametrize("max_batch", [1, 4, 16])
@pytest.mark.parametrize(
    ("variant", "heads", "group_size", "budget", "signed"),
    [
        ("qsa", 4, 4, 512, False),
        ("dsa", 64, 1, 2048, True),
        ("dsa", 4, 4, 512, False),
    ],
)
def test_isoindex_tuning_contract_invariants(
    sm_count: int,
    lsb_bits: int,
    max_batch: int,
    variant: str,
    heads: int,
    group_size: int,
    budget: int,
    signed: bool,
):
    dev = _fake_device(sm_count, cc=(12, 1) if sm_count <= 48 else (12, 0))
    choices_by_effort: dict[str, set[IsoIndexConfig]] = {}
    for effort in ("off", "default", "audit"):
        query = IsoIndexQuery(
            variant=variant,
            num_index_heads=heads,
            group_size=group_size,
            budget_groups=budget,
            lsb_bits=lsb_bits,
            max_batch=max_batch,
            max_groups=16384,
            signed_weights=signed,
            autotune_effort=effort,
        )
        validate_query(query)
        dcfg = default_config(query, dev)
        validate_config(query, dcfg, dev)
        choices = tuple(cfg for _, cfg in ISOINDEX_TUNING.choices(query, dev))
        choices_by_effort[effort] = set(choices)
        assert dcfg in choices
        if effort == "off":
            assert choices == (dcfg,)
        for cfg in choices:
            validate_config(query, cfg, dev)
            assert (
                ISOINDEX_TUNING.decode_config(ISOINDEX_TUNING.encode_config(cfg)) == cfg
            )
            p1, flt, ref = resolve_ctas(
                variant=variant,
                batch=max_batch,
                max_groups=query.max_groups,
                num_sms=sm_count,
                config=cfg,
                num_index_heads=heads,
                lsb_bits=lsb_bits,
            )
            assert p1 >= 1 and flt >= 1 and ref >= 1
    assert (
        choices_by_effort["off"]
        <= choices_by_effort["default"]
        <= choices_by_effort["audit"]
    )


def test_isoindex_plane_specs_and_pool_views():
    for lsb_bits, expected_bytes_per_group in ((2, 66), (4, 98)):
        specs = plane_specs(4, lsb_bits)
        assert len(specs) == 3
        assert bytes_per_page(lsb_bits) == PAGE_SIZE_GROUPS * expected_bytes_per_group
        pool = IsoIndexPagedPool.allocate(4, lsb_bits, device="cpu")
        assert pool.bytes_per_page() == bytes_per_page(lsb_bits)
        assert pool.nbytes() == 4 * bytes_per_page(lsb_bits)
        alias = IsoIndexPagedPool.from_views(pool.msb_u8, pool.lsb_u8, pool.scale_s2)
        assert alias.msb_u8.data_ptr() == pool.msb_u8.data_ptr()


def test_isoindex_compile_jobs_distinguish_qsa_knobs():
    from b12x.attention import isoindex

    caps = isoindex.Caps(
        device="cuda:0",
        variant="qsa",
        num_index_heads=4,
        group_size=4,
        budget_groups=512,
        lsb_bits=2,
        max_batch=8,
        max_groups=16384,
    )
    p = isoindex.plan(caps)
    c_base = IsoIndexConfig()
    c_wave_only = IsoIndexConfig(p1_wave_mult=2, flt_wave_mult=4, ref_wave_mult=12)
    c_quad = IsoIndexConfig(pass1_quad=True)
    c_vec4 = IsoIndexConfig(filter_vec4=True)
    c_nc = IsoIndexConfig(refine_cache_nc=True)
    dev = _fake_device(48, cc=(12, 1))
    keys = lambda cfg: p._compile_jobs(cfg, dev)
    k_base = keys(c_base)
    assert k_base == keys(c_wave_only)
    assert k_base != keys(c_quad)
    assert k_base != keys(c_vec4)
    assert k_base != keys(c_nc)


def test_isoindex_is_supported_and_supports_contracts(monkeypatch):
    import b12x._lib.gating as gating
    from b12x.attention import isoindex

    monkeypatch.setattr(gating, "has_cutlass_dsl", lambda *_a, **_kw: True)
    for cc, expected in (
        ((12, 0), True),
        ((12, 1), True),
        ((10, 3), False),
        ((9, 0), False),
    ):
        monkeypatch.setattr(
            gating, "get_compute_capability", lambda _dev=None, _cc=cc: _cc
        )
        assert isoindex.is_supported("cuda:0") is expected
        dsa_caps = isoindex.Caps(
            device="cuda:0",
            variant="dsa",
            num_index_heads=64,
            group_size=1,
            budget_groups=2048,
            lsb_bits=4,
            max_batch=1,
            max_groups=8192,
            signed_weights=True,
        )
        assert isoindex.supports(dsa_caps) is expected

    monkeypatch.setattr(gating, "get_compute_capability", lambda _dev=None: (12, 1))
    monkeypatch.setattr(gating, "has_cutlass_dsl", lambda *_a, **_kw: False)
    assert not isoindex.is_supported("cuda:0")

    with pytest.raises(ValueError, match="num_index_heads"):
        validate_query(
            IsoIndexQuery(
                variant="dsa", num_index_heads=8, group_size=1, budget_groups=2048
            )
        )
    with pytest.raises(ValueError, match="budget_groups"):
        validate_query(
            IsoIndexQuery(
                variant="dsa", num_index_heads=64, group_size=1, budget_groups=1024
            )
        )


def test_isoindex_resolve_ctas_sizing_and_caps():
    p1_std, flt_std, ref_qsa = resolve_ctas(
        variant="qsa",
        batch=1,
        max_groups=1024,
        num_sms=188,
        config=IsoIndexConfig(
            pass1_quad=False,
            filter_vec4=False,
            p1_wave_mult=4,
            flt_wave_mult=4,
            ref_wave_mult=12,
        ),
        num_index_heads=4,
        lsb_bits=2,
    )
    p1_quad, flt_v4, _ = resolve_ctas(
        variant="qsa",
        batch=1,
        max_groups=1024,
        num_sms=188,
        config=IsoIndexConfig(
            pass1_quad=True,
            filter_vec4=True,
            p1_wave_mult=4,
            flt_wave_mult=4,
            ref_wave_mult=12,
        ),
        num_index_heads=4,
        lsb_bits=2,
    )
    assert p1_std == 16 and p1_quad == 8
    assert flt_std == 4 and flt_v4 == 1
    assert ref_qsa == 32

    _, _, ref_dsa_lsb2 = resolve_ctas(
        variant="dsa",
        batch=1,
        max_groups=256,
        num_sms=188,
        config=IsoIndexConfig(ref_wave_mult=12),
        num_index_heads=64,
        lsb_bits=2,
    )
    _, _, ref_dsa_lsb4 = resolve_ctas(
        variant="dsa",
        batch=1,
        max_groups=256,
        num_sms=188,
        config=IsoIndexConfig(ref_wave_mult=12),
        num_index_heads=64,
        lsb_bits=4,
    )
    assert ref_dsa_lsb2 == 4 and ref_dsa_lsb4 == 16


def test_isoindex_gauge_and_reference_math():
    torch.manual_seed(0)
    lut2, sub2 = compute_nested_tables(2)
    lut4, sub4 = compute_nested_tables(4)
    assert lut2.shape == (16,) and sub2.shape == (4, 3)
    assert lut4.shape == (64,) and sub4.shape == (4, 15)

    q_fit = torch.randn(256, D_IDX)
    k_fit = torch.randn(256, D_IDX) * 2.0 + 0.5
    gauge = fit_centered_bures_gauge(q_fit, k_fit)
    prod = gauge.GQ_nope @ gauge.GK_nope
    assert torch.allclose(prod, torch.eye(64), atol=1e-4, rtol=1e-4)

    scores = exact_relu_index_scores(
        torch.randn(2, 4, D_IDX),
        torch.randn(32, D_IDX),
    )
    assert scores.shape == (2, 32) and (scores >= 0).all()


@pytest.mark.skipif(
    not _cuda_enabled(),
    reason="Requires SM120/SM121 CUDA GPU and FLARE_RUN_CUDA_TESTS=1",
)
@pytest.mark.parametrize("active_sms", [None, 40])
@pytest.mark.parametrize("lsb_bits", [2, 4])
def test_isoindex_qsa_pack_and_select_recall_cuda(
    active_sms: int | None,
    lsb_bits: int,
):
    from contextlib import nullcontext

    from b12x.attention import isoindex
    from b12x.preparation import PreparationSession, limit_active_sm_count

    torch.manual_seed(123 + lsb_bits)
    dev = torch.device("cuda:0")
    batch = 2
    n_groups = 2048  # 8192 tokens -> select top 512 groups (2051 positions)
    n_pages = n_groups // PAGE_SIZE_GROUPS

    ctx = limit_active_sm_count(active_sms) if active_sms is not None else nullcontext()
    with ctx:
        caps = isoindex.Caps(
            device=dev,
            variant="qsa",
            num_index_heads=4,
            group_size=4,
            budget_groups=512,
            lsb_bits=lsb_bits,
            max_batch=batch,
            max_groups=n_groups,
        )
        p = isoindex.plan(caps)
        with PreparationSession(device=dev, autotune=False) as session:
            p = session.prepare(
                (p.request(name="test", prepare_call=p._benchmark_call),)
            ).plans["test"]

        k_comp = torch.randn((n_groups, D_IDX), device=dev, dtype=torch.bfloat16)
        iq = torch.randn((batch, 4, D_IDX), device=dev, dtype=torch.bfloat16)
        # Boost 64 clear top groups so top-k recall is strongly distinguishable.
        for b in range(batch):
            for idx in range(64):
                k_comp[b * 64 + idx] = iq[b].mean(dim=0) * 3.0

        gauge = isoindex.fit_centered_bures_gauge(iq.reshape(-1, D_IDX), k_comp)
        pool = isoindex.IsoIndexPagedPool.allocate(n_pages, lsb_bits, dev)
        slots = torch.arange(n_groups, device=dev, dtype=torch.int32)
        isoindex.pack_groups(
            p, pool=pool, gauge=gauge, k_in=k_comp, slot_mapping=slots, from_raw=False
        )

        bt = (
            torch.arange(n_pages, device=dev, dtype=torch.int32)
            .unsqueeze(0)
            .expand(batch, -1)
            .contiguous()
        )
        seqlen = n_groups * 4
        qpos = torch.full((batch,), seqlen - 1, device=dev, dtype=torch.int64)
        seqlens = torch.full((batch,), seqlen, device=dev, dtype=torch.int32)
        out_pos = torch.full((batch, 512 * 4 + 3), -999, device=dev, dtype=torch.int32)

        binding = isoindex.bind(
            p,
            pool=pool,
            gauge=gauge,
            index_query=iq,
            comp_block_table=bt,
            query_positions=qpos,
            sequence_lengths=seqlens,
            selected_positions=out_pos,
        )
        got = isoindex.run(binding)
        torch.cuda.synchronize(dev)

        ref_scores = exact_relu_index_scores(iq, k_comp)
        for b in range(batch):
            ref_top = set(torch.topk(ref_scores[b], 512).indices.tolist())
            got_pos = [int(x) for x in got[b].tolist() if int(x) >= 0]
            got_groups = {pos // 4 for pos in got_pos}
            recall = len(ref_top & got_groups) / 512.0
            assert recall >= 0.90, (
                f"QSA Rec@512={recall:.3f} < 0.90 (lsb={lsb_bits}, sms={active_sms})"
            )


@pytest.mark.skipif(
    not _cuda_enabled(),
    reason="Requires SM120/SM121 CUDA GPU and FLARE_RUN_CUDA_TESTS=1",
)
@pytest.mark.parametrize("active_sms", [None, 40])
def test_isoindex_dsa64_pack_select_and_cuda_graph(active_sms: int | None):
    from contextlib import nullcontext

    from b12x.attention import isoindex
    from b12x.preparation import PreparationSession, limit_active_sm_count

    torch.manual_seed(99)
    dev = torch.device("cuda:0")
    batch = 2
    n_groups = 4096
    n_pages = n_groups // PAGE_SIZE_GROUPS

    ctx = limit_active_sm_count(active_sms) if active_sms is not None else nullcontext()
    with ctx:
        caps = isoindex.Caps(
            device=dev,
            variant="dsa",
            num_index_heads=64,
            group_size=1,
            budget_groups=2048,
            lsb_bits=4,
            max_batch=batch,
            max_groups=n_groups,
            signed_weights=True,
        )
        p = isoindex.plan(caps)
        with PreparationSession(device=dev, autotune=True) as session:
            p = session.prepare(
                (p.request(name="test", prepare_call=p._benchmark_call),)
            ).plans["test"]

        k_comp = torch.randn((n_groups, D_IDX), device=dev, dtype=torch.bfloat16)
        iq = torch.randn((batch, 64, D_IDX), device=dev, dtype=torch.bfloat16)
        hw = torch.randn((batch, 64), device=dev, dtype=torch.float32) * 0.25 + 0.5
        gauge = isoindex.IsoIndexGauge.identity(dev)
        pool = isoindex.IsoIndexPagedPool.allocate(n_pages, 4, dev)
        slots = torch.arange(n_groups, device=dev, dtype=torch.int32)
        isoindex.pack_groups(
            p, pool=pool, gauge=gauge, k_in=k_comp, slot_mapping=slots, from_raw=False
        )

        bt = (
            torch.arange(n_pages, device=dev, dtype=torch.int32)
            .unsqueeze(0)
            .expand(batch, -1)
            .contiguous()
        )
        qpos = torch.full((batch,), n_groups - 1, device=dev, dtype=torch.int64)
        seqlens = torch.full((batch,), n_groups, device=dev, dtype=torch.int32)
        out_eager = torch.full((batch, 2048), -999, device=dev, dtype=torch.int32)
        out_graph = torch.full((batch, 2048), -999, device=dev, dtype=torch.int32)
        scratch = tuple(
            torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
            for spec in p.prepared.state.scratch_specs()
        )

        b_eager = isoindex.bind(
            p,
            scratch=scratch,
            pool=pool,
            gauge=gauge,
            index_query=iq,
            head_weights=hw,
            comp_block_table=bt,
            query_positions=qpos,
            sequence_lengths=seqlens,
            selected_positions=out_eager,
        )
        isoindex.run(b_eager)
        torch.cuda.synchronize(dev)

        b_graph = isoindex.bind(
            p,
            scratch=scratch,
            pool=pool,
            gauge=gauge,
            index_query=iq,
            head_weights=hw,
            comp_block_table=bt,
            query_positions=qpos,
            sequence_lengths=seqlens,
            selected_positions=out_graph,
        )
        g_obj = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_obj):
            isoindex.run(b_graph)
        out_graph.fill_(-999)
        g_obj.replay()
        torch.cuda.synchronize(dev)

        assert torch.equal(
            torch.sort(out_graph, dim=-1).values,
            torch.sort(out_eager, dim=-1).values,
        )
        ref_scores = exact_relu_index_scores(iq, k_comp, head_weights=hw)
        for b in range(batch):
            ref_top = set(torch.topk(ref_scores[b], 2048).indices.tolist())
            got_set = {int(x) for x in out_graph[b].tolist() if int(x) >= 0}
            recall = len(ref_top & got_set) / 2048.0
            assert recall >= 0.88, (
                f"DSA64 Rec@2048={recall:.3f} < 0.88 (sms={active_sms})"
            )


def test_isoindex_aliasing_autograd_and_non_cuda_rejected():
    from b12x.attention import isoindex
    from b12x.attention.isoindex._preparation import _check_no_alias, _check_tensor

    bad_caps = isoindex.Caps(
        device="cpu",
        variant="qsa",
        num_index_heads=4,
        group_size=4,
        budget_groups=512,
        lsb_bits=2,
        max_batch=1,
        max_groups=1024,
    )
    with pytest.raises(ValueError, match="CUDA device"):
        isoindex.plan(bad_caps)

    base = torch.zeros((2, 2051), dtype=torch.int32)
    with pytest.raises(ValueError, match="must not alias"):
        _check_no_alias("selected_positions", base, (("comp_block_table", base),))

    grad_t = torch.zeros((2, 4, 128), dtype=torch.float32, requires_grad=True)
    with pytest.raises(ValueError, match="must not require grad"):
        _check_tensor(
            "index_query", grad_t, device=torch.device("cpu"), dtype=torch.float32
        )


@pytest.mark.skipif(
    not _cuda_enabled(),
    reason="Requires SM120/SM121 CUDA GPU and FLARE_RUN_CUDA_TESTS=1",
)
def test_isoindex_benchmark_call_refcount_and_no_owner_leak_cuda():
    from b12x.attention import isoindex
    from b12x.preparation import PreparationSession

    dev = torch.device("cuda:0")
    caps = isoindex.Caps(
        device=dev,
        variant="qsa",
        num_index_heads=4,
        group_size=4,
        budget_groups=512,
        lsb_bits=2,
        max_batch=1,
        max_groups=1024,
        include_pack=False,
    )
    p = isoindex.plan(caps)
    with PreparationSession(device=dev, autotune=False, compile_workers=1) as session:
        res = session.prepare(
            (p.request(name="leak_check", prepare_call=p._benchmark_call),)
        )
        prepared_plan = res.plans["leak_check"]
        assert prepared_plan.prepared.owners == ()
        c1 = p._benchmark_call(prepared_plan.prepared.state)
        c2 = p._benchmark_call(prepared_plan.prepared.state)
        assert c1.owners == () and c2.owners == ()
        assert c1.output is c2.output
        c1.close()
        c1.close()
        c2.close()


def test_isoindex_multigpu_launch_device_and_stream_isolation(monkeypatch):
    import collections
    import contextlib
    import sys
    from types import SimpleNamespace

    import b12x._lib.utils.device as device_utils
    from b12x.attention.isoindex import _preparation as prep
    from b12x.attention.isoindex._tuning import IsoIndexConfig, IsoIndexQuery

    active_dev = [torch.device("cuda:0")]
    observed = []

    @contextlib.contextmanager
    def fake_cuda_device(dev):
        prev = active_dev[0]
        active_dev[0] = torch.device(dev)
        try:
            yield
        finally:
            active_dev[0] = prev

    def fake_current_stream():
        return f"stream_for_{active_dev[0]}"

    class _FakeKernel:
        def __call__(self, *args):
            observed.append((str(active_dev[0]), args[-1]))

    fake_cutlass = SimpleNamespace(
        BFloat16="bf16",
        Float16="f16",
        Float32=float,
        Int32=int,
        Int64=int,
        Uint8="u8",
        Uint32="u32",
    )
    monkeypatch.setitem(sys.modules, "cutlass", fake_cutlass)
    monkeypatch.setitem(
        sys.modules,
        "b12x.attention.isoindex._kernels_qsa",
        SimpleNamespace(tensor_ptr=lambda _t, _dt: 0),
    )
    monkeypatch.setattr(torch.cuda, "device", fake_cuda_device)
    monkeypatch.setattr(device_utils, "current_cuda_stream", fake_current_stream)
    observed_sm_calls = []

    def fake_get_active_sm_count(dev, stream=None):
        observed_sm_calls.append((str(dev), str(active_dev[0]), stream))
        return 48

    monkeypatch.setattr(
        "b12x.preparation.get_active_sm_count", fake_get_active_sm_count
    )

    q = IsoIndexQuery(
        variant="qsa",
        num_index_heads=4,
        group_size=4,
        budget_groups=512,
        lsb_bits=2,
        max_batch=1,
        max_groups=1024,
        include_pack=False,
    )
    cfg = IsoIndexConfig()
    fk = _FakeKernel()
    state = prep.PreparedIsoIndex(
        query=q,
        config=cfg,
        device=torch.device("cuda:1"),
        select_programs=collections.defaultdict(lambda: fk),
        pack_programs=None,
        lut=torch.zeros((4,), dtype=torch.float32),
        sub_thresh=torch.zeros((3,), dtype=torch.float32),
        dummy_f32=torch.zeros((128,), dtype=torch.float32),
        dummy_i64=torch.zeros((1,), dtype=torch.int64),
        identity_req_ids=torch.zeros((1,), dtype=torch.int64),
    )
    dummy_iq = torch.zeros((1, 4, 128), dtype=torch.bfloat16)
    dummy_1d = torch.zeros((16,), dtype=torch.uint8)
    pool = prep.IsoIndexPagedPool.allocate(1, 2, torch.device("cpu"))
    from b12x.attention.isoindex.reference import IsoIndexGauge

    gauge = IsoIndexGauge.identity("cpu")
    ws = {spec.name: dummy_1d for spec in state.scratch_specs()}
    binding = prep.Binding(
        plan=SimpleNamespace(),
        pool=pool,
        gauge=gauge,
        index_query=dummy_iq,
        comp_block_table=torch.zeros((1, 32), dtype=torch.int32),
        query_positions=torch.zeros((1,), dtype=torch.int64),
        sequence_lengths=torch.zeros((1,), dtype=torch.int32),
        selected_positions=torch.zeros((1, 2051), dtype=torch.int32),
        ws=ws,
    )
    state.run(binding)
    assert active_dev[0] == torch.device("cuda:0")
    assert len(observed) == 6
    assert all(dev == "cuda:1" and st == "stream_for_cuda:1" for dev, st in observed), (
        f"bad device/stream isolation: {observed}"
    )
    assert observed_sm_calls == [("cuda:1", "cuda:1", "stream_for_cuda:1")]


@pytest.mark.skipif(
    not _cuda_enabled(),
    reason="Requires SM120/SM121 CUDA GPU and FLARE_RUN_CUDA_TESTS=1",
)
def test_pool_from_views_alignment_and_grad_guards_cpu():
    from b12x.attention import isoindex

    n_pages = 2
    lsb_bits = 4
    msb_bytes = n_pages * PAGE_SIZE_GROUPS * 32
    lsb_bytes = n_pages * PAGE_SIZE_GROUPS * 64
    s2_elems = n_pages * PAGE_SIZE_GROUPS

    # 8-byte offset views via from_views must succeed
    msb_buf = torch.zeros(msb_bytes + 16, dtype=torch.uint8)
    lsb_buf = torch.zeros(lsb_bytes + 16, dtype=torch.uint8)
    s2_buf = torch.zeros(s2_elems + 8, dtype=torch.float16)
    pool_ok = isoindex.IsoIndexPagedPool.from_views(
        msb_buf[8 : 8 + msb_bytes].view(n_pages, PAGE_SIZE_GROUPS, 32),
        lsb_buf[8 : 8 + lsb_bytes].view(n_pages, PAGE_SIZE_GROUPS, 64),
        s2_buf[4 : 4 + s2_elems].view(n_pages, PAGE_SIZE_GROUPS),
    )
    assert pool_ok.num_pages == n_pages
    assert pool_ok.lsb_bits == 4

    # 4-byte offset on lsb_u8 must be rejected (64-bit ld.global.nc.v2.u32 requires 8-byte alignment)
    with pytest.raises(ValueError, match="8-byte aligned"):
        isoindex.IsoIndexPagedPool.from_views(
            msb_buf[8 : 8 + msb_bytes].view(n_pages, PAGE_SIZE_GROUPS, 32),
            lsb_buf[4 : 4 + lsb_bytes].view(n_pages, PAGE_SIZE_GROUPS, 64),
            s2_buf[4 : 4 + s2_elems].view(n_pages, PAGE_SIZE_GROUPS),
        )

    # requires_grad=True on scale_s2 must be rejected
    s2_grad = torch.zeros(
        (n_pages, PAGE_SIZE_GROUPS), dtype=torch.float16, requires_grad=True
    )
    with pytest.raises(ValueError, match="grad"):
        isoindex.IsoIndexPagedPool.from_views(
            msb_buf[:msb_bytes].view(n_pages, PAGE_SIZE_GROUPS, 32),
            lsb_buf[:lsb_bytes].view(n_pages, PAGE_SIZE_GROUPS, 64),
            s2_grad,
        )


def test_dsa64_bounds_unmapped_inactive_and_pack_guards_cuda():
    """Verify G_b clamp (qpos & seqlen > max_groups), narrow/unmapped/OOB pages, inactive request_ids=-1,
    from_raw=True rejection for group_size=1, overlapping scratch rejection, and single-arena disjoint slices."""
    if not _cuda_enabled():
        pytest.skip("FLARE_RUN_CUDA_TESTS=1 + SM120/SM121 CUDA required")
    from b12x.attention import isoindex
    from b12x.preparation import PreparationSession

    dev = torch.device("cuda:0")
    torch.manual_seed(2026)

    # Non-4-multiple max_groups (2307 % 4 == 3) forces misaligned lu_scratch rows on odd batch indices
    batch = 4
    max_groups = 2307
    n_pages = (max_groups + PAGE_SIZE_GROUPS - 1) // PAGE_SIZE_GROUPS  # 73 pages

    caps = isoindex.Caps(
        device=dev,
        variant="dsa",
        num_index_heads=64,
        group_size=1,
        budget_groups=2048,
        lsb_bits=4,
        max_batch=batch,
        max_groups=max_groups,
        signed_weights=True,
    )
    p = isoindex.plan(caps)
    with PreparationSession(device=dev, autotune=False, compile_workers=1) as session:
        p = session.prepare(
            (p.request(name="dsa_edge", prepare_call=p._benchmark_call),)
        ).plans["dsa_edge"]

        # Should-Fix 6: IsoIndexGauge.identity works even when default device is CUDA
        with torch.device(dev):
            gauge = isoindex.IsoIndexGauge.identity(dev)

        k_comp = torch.randn((max_groups, D_IDX), device=dev, dtype=torch.bfloat16)
        iq = torch.randn((batch, 64, D_IDX), device=dev, dtype=torch.bfloat16)
        # Negative head weights on row 1 so mapped groups have negative scores and unmapped groups must NOT outrank them!
        hw = torch.randn((batch, 64), device=dev, dtype=torch.float32) * 0.25 + 0.5
        hw[1] = -torch.abs(hw[1]) - 0.5
        pool = isoindex.IsoIndexPagedPool.allocate(n_pages, 4, dev)

        # Should-Fix 5: from_raw=True must be rejected when group_size != 4
        with pytest.raises(ValueError, match="group_size=4"):
            isoindex.pack_groups(
                p,
                pool=pool,
                gauge=gauge,
                k_in=torch.zeros((2, 4, D_IDX), device=dev, dtype=torch.bfloat16),
                slot_mapping=torch.arange(2, device=dev, dtype=torch.int32),
                from_raw=True,
                group_pos=torch.zeros(2, device=dev, dtype=torch.int64),
                k_norm_w=torch.zeros(D_IDX, device=dev, dtype=torch.float32),
                rope_cos=torch.ones((16, 32), device=dev, dtype=torch.float32),
                rope_sin=torch.zeros((16, 32), device=dev, dtype=torch.float32),
            )

        # Include negative and OOB slots to verify pack bounds guard
        slots = torch.cat(
            [
                torch.arange(max_groups, device=dev, dtype=torch.int32),
                torch.tensor(
                    [-1, n_pages * PAGE_SIZE_GROUPS + 7], device=dev, dtype=torch.int32
                ),
            ]
        )
        k_pack = torch.cat(
            [k_comp, torch.zeros((2, D_IDX), device=dev, dtype=torch.bfloat16)], dim=0
        )
        isoindex.pack_groups(
            p, pool=pool, gauge=gauge, k_in=k_pack, slot_mapping=slots, from_raw=False
        )

        # Should-Fix 7: overlapping scratch buffers (same tensor for hist_L and hist_U) rejected,
        # while disjoint 16-byte-aligned slices of a single arena succeed!
        specs = p.prepared.state.scratch_specs()
        assert all(s.name != "isoindex.out_group_ids" for s in specs)
        names = [s.name for s in specs]
        ind_scratch = [
            torch.empty(s.shape, dtype=s.dtype, device=s.device) for s in specs
        ]
        bad_scratch = list(ind_scratch)
        bad_scratch[names.index("isoindex.hist_U")] = bad_scratch[
            names.index("isoindex.hist_L")
        ]
        bt_full = (
            torch.arange(n_pages, device=dev, dtype=torch.int32)
            .unsqueeze(0)
            .expand(batch, -1)
            .contiguous()
        )
        out = torch.full((batch, 2048), -999, device=dev, dtype=torch.int32)
        with pytest.raises(ValueError, match="alias"):
            isoindex.bind(
                p,
                scratch=tuple(bad_scratch),
                pool=pool,
                gauge=gauge,
                index_query=iq,
                head_weights=hw,
                comp_block_table=bt_full,
                query_positions=torch.full(
                    (batch,), max_groups - 1, device=dev, dtype=torch.int64
                ),
                sequence_lengths=torch.full(
                    (batch,), max_groups, device=dev, dtype=torch.int32
                ),
                selected_positions=out,
            )

        # Disjoint slices from one shared byte arena
        offsets = []
        cursor = 0
        for s in specs:
            cursor = (cursor + 15) & ~15
            offsets.append((cursor, cursor + s.nbytes))
            cursor += s.nbytes
        arena = torch.empty(cursor, dtype=torch.uint8, device=dev)
        arena_scratch = tuple(
            arena[lo:hi].view(s.dtype).view(s.shape)
            for (lo, hi), s in zip(offsets, specs, strict=True)
        )

        # Independent test rows:
        # Row 0: Clamp row — BOTH qpos and seqlen exceed max_groups!
        # Row 1: Top-K row with unmapped (-1) and OOB (== n_pages) pages + negative signed weights -> ONLY mapped groups returned!
        # Row 2: Inactive row (request_ids == -1) -> all -1 output, zero OOB reads!
        # Row 3: Select-all short row (G_b = 96 <= 2048) with middle page 1 == -1 and page 2 == n_pages -> only page 0 (0..31) emitted!
        bt = bt_full.clone()
        # Row 1: unmap pages 5, 10 (-1) and set pages 15, 20 to OOB (n_pages, n_pages + 3)
        bt[1, 5] = -1
        bt[1, 10] = -1
        bt[1, 15] = n_pages
        bt[1, 20] = n_pages + 3
        unmapped_row1 = set()
        for pg in (5, 10, 15, 20):
            unmapped_row1.update(range(pg * 32, min((pg + 1) * 32, max_groups)))
        # Row 3: only page 0 mapped; page 1 unmapped (-1), page 2 OOB (n_pages)
        bt[3, 1] = -1
        bt[3, 2] = n_pages

        req_ids = torch.tensor([0, 1, -1, 3], device=dev, dtype=torch.int64)
        qpos = torch.tensor(
            [max_groups + 1000, max_groups - 1, 100, 95], device=dev, dtype=torch.int64
        )
        seqlens = torch.tensor(
            [max_groups + 50000, max_groups, max_groups, 96],
            device=dev,
            dtype=torch.int32,
        )

        b = isoindex.bind(
            p,
            scratch=arena_scratch,
            pool=pool,
            gauge=gauge,
            index_query=iq,
            head_weights=hw,
            comp_block_table=bt,
            query_positions=qpos,
            sequence_lengths=seqlens,
            request_ids=req_ids,
            selected_positions=out,
        )
        isoindex.run(b)
        torch.cuda.synchronize(dev)

        ref_scores = exact_relu_index_scores(iq, k_comp, head_weights=hw)

        # Row 0: clamped cleanly to max_groups
        got0 = out[0].tolist()
        assert all(0 <= x < max_groups for x in got0)
        ref0 = set(torch.topk(ref_scores[0], 2048).indices.tolist())
        assert len(ref0 & set(got0)) / 2048.0 >= 0.88

        # Row 1: strictly backed mapped groups only (zero unmapped or OOB groups even with negative scores!)
        got1 = out[1].tolist()
        assert all(0 <= x < max_groups for x in got1)
        assert not (set(got1) & unmapped_row1), (
            "unmapped or OOB page leaked into DSA top-K output!"
        )

        # Row 2: inactive request_id == -1 -> all -1
        assert all(x == -1 for x in out[2].tolist())

        # Row 3: select-all compacted mapped groups (only page 0 = 0..31) followed by -1
        got3 = out[3].tolist()
        assert got3[:32] == list(range(32))
        assert all(x == -1 for x in got3[32:])

        # Separate narrow-table check: table_stride (66 pages = 2112 groups) < G_b (max_groups = 2307)
        narrow_pages = 66
        bt_narrow = bt_full[:, :narrow_pages].contiguous()
        out_narrow = torch.full((batch, 2048), -999, device=dev, dtype=torch.int32)
        b_narrow = isoindex.bind(
            p,
            scratch=arena_scratch,
            pool=pool,
            gauge=gauge,
            index_query=iq,
            head_weights=hw,
            comp_block_table=bt_narrow,
            query_positions=torch.full(
                (batch,), max_groups - 1, device=dev, dtype=torch.int64
            ),
            sequence_lengths=torch.full(
                (batch,), max_groups, device=dev, dtype=torch.int32
            ),
            selected_positions=out_narrow,
        )
        isoindex.run(b_narrow)
        torch.cuda.synchronize(dev)
        backed_limit = narrow_pages * PAGE_SIZE_GROUPS
        for row in range(batch):
            got = out_narrow[row].tolist()
            assert all(0 <= x < backed_limit for x in got), (
                f"narrow-table row={row} emitted group beyond backed_limit={backed_limit}"
            )


@pytest.mark.parametrize("pass1_quad", [False, True])
def test_qsa_short_row_tail_inactive_rope_and_tiebreak_cuda(pass1_quad: bool):
    """Verify QSA short-row contiguous tail layout, inactive request_ids=-1 (both pass1 & pass1_quad),
    OOB/zero-row RoPE guards in pack & prep, and deterministic ascending-gid tie-breaking across eager & CUDAGraph."""
    if not _cuda_enabled():
        pytest.skip("FLARE_RUN_CUDA_TESTS=1 + SM120/SM121 CUDA required")
    from b12x.attention import isoindex
    from b12x.preparation import PreparationSession

    dev = torch.device("cuda:0")
    torch.manual_seed(2027)

    max_groups = 1024
    n_pages = max_groups // PAGE_SIZE_GROUPS
    batch = 4

    caps = isoindex.Caps(
        device=dev,
        variant="qsa",
        num_index_heads=4,
        group_size=4,
        budget_groups=512,
        lsb_bits=4,
        max_batch=batch,
        max_groups=max_groups,
        apply_norm_rope=True,
        include_pack=True,
    )
    p = isoindex.plan(caps, override=isoindex.IsoIndexConfig(pass1_quad=pass1_quad))
    with PreparationSession(device=dev, autotune=False, compile_workers=1) as session:
        p = session.prepare(
            (p.request(name="qsa_r3", prepare_call=p._benchmark_call),)
        ).plans["qsa_r3"]

        gauge = isoindex.IsoIndexGauge.identity(dev)
        pool = isoindex.IsoIndexPagedPool.allocate(n_pages, 4, dev)
        rope_rows = 64
        rope_cos = torch.ones((rope_rows, 32), device=dev, dtype=torch.float32)
        rope_sin = torch.zeros((rope_rows, 32), device=dev, dtype=torch.float32)
        knw = torch.zeros(D_IDX, device=dev, dtype=torch.float32)
        qnw = torch.zeros(D_IDX, device=dev, dtype=torch.float32)

        # Blocker 4: zero-row rope tables rejected in both pack_groups and bind
        with pytest.raises(ValueError, match="rope_cos"):
            isoindex.pack_groups(
                p,
                pool=pool,
                gauge=gauge,
                k_in=torch.zeros((1, 4, D_IDX), device=dev, dtype=torch.bfloat16),
                slot_mapping=torch.zeros(1, device=dev, dtype=torch.int32),
                from_raw=True,
                group_pos=torch.zeros(1, device=dev, dtype=torch.int64),
                k_norm_w=knw,
                rope_cos=torch.empty((0, 32), device=dev, dtype=torch.float32),
                rope_sin=torch.empty((0, 32), device=dev, dtype=torch.float32),
            )

        # Pack all groups + skipped slot (-1) with group_pos=-1 + valid slot with OOB group_pos
        k_raw = torch.randn(
            (max_groups + 2, 4, D_IDX), device=dev, dtype=torch.bfloat16
        )
        gpos = torch.cat(
            [
                torch.arange(max_groups, device=dev, dtype=torch.int64) % rope_rows,
                torch.tensor([-1, rope_rows + 500], device=dev, dtype=torch.int64),
            ]
        )
        slots = torch.cat(
            [
                torch.arange(max_groups, device=dev, dtype=torch.int32),
                torch.tensor([-1, 0], device=dev, dtype=torch.int32),
            ]
        )
        isoindex.pack_groups(
            p,
            pool=pool,
            gauge=gauge,
            k_in=k_raw,
            slot_mapping=slots,
            from_raw=True,
            group_pos=gpos,
            k_norm_w=knw,
            rope_cos=rope_cos,
            rope_sin=rope_sin,
        )

        bt = (
            torch.arange(n_pages, device=dev, dtype=torch.int32)
            .unsqueeze(0)
            .expand(batch, -1)
            .contiguous()
        )
        out = torch.full((batch, 2051), -999, device=dev, dtype=torch.int32)

        with pytest.raises(ValueError, match="rope_cos"):
            isoindex.bind(
                p,
                pool=pool,
                gauge=gauge,
                index_query=torch.zeros(
                    (batch, 4, D_IDX), device=dev, dtype=torch.bfloat16
                ),
                comp_block_table=bt,
                query_positions=torch.zeros(batch, device=dev, dtype=torch.int64),
                sequence_lengths=torch.full(
                    (batch,), 4096, device=dev, dtype=torch.int32
                ),
                selected_positions=out,
                q_norm_w=qnw,
                rope_cos=torch.empty((0, 32), device=dev, dtype=torch.float32),
                rope_sin=torch.empty((0, 32), device=dev, dtype=torch.float32),
            )

        # Row 0: short row eff_toks=5 -> [0, 1, 2, 3, 4, -1, ...] (Should-Fix 3!)
        # Row 1: short row eff_toks=7 -> [0, 1, 2, 3, 4, 5, 6, -1, ...]
        # Row 2: inactive request_ids == -1 with OOB query_position=-1 -> all -1 (Blockers 1 & 4!)
        # Row 3: exact all-zero tie across 1024 groups (> 512) with OOB query_position -> lowest 512 groups [0..511]! (Should-Fix 4!)
        iq = torch.zeros((batch, 4, D_IDX), device=dev, dtype=torch.bfloat16)
        req_ids = torch.tensor([0, 1, -1, 3], device=dev, dtype=torch.int64)
        qpos = torch.tensor(
            [4, 6, -1, max_groups * 4 - 1], device=dev, dtype=torch.int64
        )
        seqlens = torch.tensor(
            [5, 7, 4096, max_groups * 4], device=dev, dtype=torch.int32
        )

        binding = isoindex.bind(
            p,
            pool=pool,
            gauge=gauge,
            index_query=iq,
            comp_block_table=bt,
            query_positions=qpos,
            sequence_lengths=seqlens,
            request_ids=req_ids,
            selected_positions=out,
            q_norm_w=qnw,
            rope_cos=rope_cos,
            rope_sin=rope_sin,
        )
        isoindex.run(binding)
        torch.cuda.synchronize(dev)
        eager_out = out.clone()

        # Verify short-row contiguous prefix + tail
        assert eager_out[0].tolist() == [0, 1, 2, 3, 4] + [-1] * (2051 - 5)
        assert eager_out[1].tolist() == [0, 1, 2, 3, 4, 5, 6] + [-1] * (2051 - 7)
        # Verify inactive row
        assert all(x == -1 for x in eager_out[2].tolist())
        # Verify deterministic ascending group-ID tie-breaking (lowest 512 groups: 0..511 -> tokens 0..2047)
        row3_groups = sorted({x // 4 for x in eager_out[3, :2048].tolist()})
        assert row3_groups == list(range(512)), (
            f"expected lowest 512 groups on zero tie, got min={row3_groups[0]} max={row3_groups[-1]}"
        )
        assert eager_out[3, 2048:].tolist() == [-1, -1, -1]

        # Capture CUDAGraph and verify identical tie-break & short-row output on replay!
        out.fill_(-777)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            isoindex.run(binding)
        g.replay()
        torch.cuda.synchronize(dev)
        assert set(out[3, :2048].tolist()) == set(range(2048))
        assert out[0].tolist() == eager_out[0].tolist()
        assert out[2].tolist() == eager_out[2].tolist()


def test_dsa_deterministic_tiebreak_eager_and_graph_cuda():
    """Verify DSA exact-tie deterministic ascending group-ID selection across eager & CUDAGraph replay."""
    if not _cuda_enabled():
        pytest.skip("FLARE_RUN_CUDA_TESTS=1 + SM120/SM121 CUDA required")
    from b12x.attention import isoindex
    from b12x.preparation import PreparationSession

    dev = torch.device("cuda:0")
    torch.manual_seed(2028)

    max_groups = 2560
    n_pages = max_groups // PAGE_SIZE_GROUPS
    caps = isoindex.Caps(
        device=dev,
        variant="dsa",
        num_index_heads=64,
        group_size=1,
        budget_groups=2048,
        lsb_bits=2,
        max_batch=1,
        max_groups=max_groups,
        signed_weights=True,
    )
    p = isoindex.plan(caps)
    with PreparationSession(device=dev, autotune=False, compile_workers=1) as session:
        p = session.prepare(
            (p.request(name="dsa_tie", prepare_call=p._benchmark_call),)
        ).plans["dsa_tie"]
        gauge = isoindex.IsoIndexGauge.identity(dev)
        pool = isoindex.IsoIndexPagedPool.allocate(n_pages, 2, dev)
        k_comp = torch.randn((max_groups, D_IDX), device=dev, dtype=torch.bfloat16)
        isoindex.pack_groups(
            p,
            pool=pool,
            gauge=gauge,
            k_in=k_comp,
            slot_mapping=torch.arange(max_groups, device=dev, dtype=torch.int32),
            from_raw=False,
        )
        bt = torch.arange(n_pages, device=dev, dtype=torch.int32).unsqueeze(0)
        iq = torch.zeros((1, 64, D_IDX), device=dev, dtype=torch.bfloat16)
        hw = torch.ones((1, 64), device=dev, dtype=torch.float32)
        out = torch.full((1, 2048), -999, device=dev, dtype=torch.int32)
        binding = isoindex.bind(
            p,
            pool=pool,
            gauge=gauge,
            index_query=iq,
            head_weights=hw,
            comp_block_table=bt,
            query_positions=torch.tensor(
                [max_groups - 1], device=dev, dtype=torch.int64
            ),
            sequence_lengths=torch.tensor([max_groups], device=dev, dtype=torch.int32),
            selected_positions=out,
        )
        isoindex.run(binding)
        torch.cuda.synchronize(dev)
        assert sorted(out[0].tolist()) == list(range(2048))

        out.fill_(-777)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            isoindex.run(binding)
        g.replay()
        torch.cuda.synchronize(dev)
        assert sorted(out[0].tolist()) == list(range(2048))
