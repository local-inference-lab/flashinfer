"""SASS, SMEM-budget, >65,535-count headroom, and skewed/all-equal exact parity
tests for MultiQuery MXFP4 ATOMS.POPC.INC.32 histogram unlock."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import cutlass
import cutlass.cute as cute
import pytest
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint16

from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr
from b12x.attention import dsa_indexer as api
from b12x.attention.dsa_indexer import hierarchical_fused, mxfp4
from b12x.attention.dsa_indexer.hierarchical_fused import (
    _MULTIQUERY_VALID_Q_TILES as _HIER_VALID_Q_TILES,
    MultiQueryHierarchicalMXFP4,
    _multiquery_hierarchical_smem_bytes,
)
from b12x.attention.dsa_indexer.mxfp4 import (
    _MULTIQUERY_HIST_BANKS,
    _MULTIQUERY_MAX_SMEM_BYTES,
    _MULTIQUERY_VALID_Q_TILES as _DENSE_VALID_Q_TILES,
    MultiQueryFusedMXFP4,
    _flat,
    _multiquery_dense_smem_bytes,
    _radix_select_u16_to_slots,
)
from b12x.preparation import PreparationSession, PreparedCall

_SM12X_AVAILABLE = torch.cuda.is_available() and torch.cuda.get_device_capability() in (
    (12, 0),
    (12, 1),
)


def _find_nvdisasm() -> str | None:
    for cand in (
        shutil.which("nvdisasm"),
        "/usr/local/cuda/bin/nvdisasm",
        "/usr/local/cuda-13.2/bin/nvdisasm",
        "/usr/local/cuda-13/bin/nvdisasm",
    ):
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


def _find_cuobjdump() -> str | None:
    for cand in (
        shutil.which("cuobjdump"),
        "/usr/local/cuda/bin/cuobjdump",
        "/usr/local/cuda-13.2/bin/cuobjdump",
        "/usr/local/cuda-13/bin/cuobjdump",
    ):
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


def test_multiquery_mxfp4_u32_histogram_smem_and_source_contract():
    """Verify u16 packed shift-atomic helper is removed and all valid configs fit 99 KiB."""
    assert not hasattr(mxfp4, "_smem_red_u16")
    assert _MULTIQUERY_HIST_BANKS == 1

    mxfp4_src = Path(mxfp4.__file__).read_text(encoding="utf-8")
    hier_src = Path(hierarchical_fused.__file__).read_text(encoding="utf-8")
    assert "hist_u16" not in mxfp4_src
    assert "hist_u16" not in hier_src
    assert "_smem_red_u16" not in mxfp4_src

    checked_dense = 0
    for heads in (1, 2, 4, 8, 16, 32, 64):
        for qt in _DENSE_VALID_Q_TILES:
            for ws in (False, True):
                if ws and qt > 6:
                    continue
                for pack4b, carry5b in ((False, False), (True, False), (False, True)):
                    if qt >= 10 and heads == 64:
                        continue
                    b = _multiquery_dense_smem_bytes(
                        heads, qt, weighted_split=ws, pack4b=pack4b, carry5b=carry5b
                    )
                    if b <= _MULTIQUERY_MAX_SMEM_BYTES:
                        checked_dense += 1
                    # Critical DeepSeek-V4.1 H=32 configs (q_tile=2..14, plus 15..16
                    # with pack4b/carry5b) must never overflow.
                    if heads == 32 and (qt <= 14 or pack4b or carry5b):
                        assert b <= _MULTIQUERY_MAX_SMEM_BYTES, (
                            f"dense SMEM overflow: heads={heads} qt={qt} ws={ws} "
                            f"pack4b={pack4b} carry5b={carry5b}: {b} > {_MULTIQUERY_MAX_SMEM_BYTES}"
                        )
    assert checked_dense > 50

    checked_hier = 0
    for heads in (1, 2, 4, 8, 16, 32, 64):
        for qt in _HIER_VALID_Q_TILES:
            if heads == 64 and qt >= 10:
                continue
            for ws in (False, True):
                if ws and qt > 6:
                    continue
                for w309 in (False, True):
                    if w309 and qt > 6:
                        continue
                    b = _multiquery_hierarchical_smem_bytes(
                        heads, qt, weighted_split=ws, hier_port_w309=w309
                    )
                    if heads == 32 and qt <= 14:
                        assert b <= _MULTIQUERY_MAX_SMEM_BYTES, (
                            f"hier SMEM overflow: heads={heads} qt={qt} ws={ws} "
                            f"w309={w309}: {b} > {_MULTIQUERY_MAX_SMEM_BYTES}"
                        )
                    if b <= _MULTIQUERY_MAX_SMEM_BYTES:
                        checked_hier += 1
    assert checked_hier > 40


@pytest.mark.skipif(not _SM12X_AVAILABLE, reason="requires SM120 or SM121 GPU")
def test_multiquery_mxfp4_sass_emits_atoms_popc_inc_32():
    """Verify compiled SASS emits ATOMS.POPC.INC.32 with zero ATOMS.ADD RZ misses."""
    nvdisasm = _find_nvdisasm()
    cuobjdump = _find_cuobjdump()
    if nvdisasm is None or cuobjdump is None:
        pytest.skip("nvdisasm / cuobjdump not available")

    import cuda.bindings.driver as cuda

    def _p(dtype):
        return make_ptr(dtype, 16, cute.AddressSpace.gmem, assumed_align=1)

    stream = cuda.CUstream(0)
    mq_dec = MultiQueryFusedMXFP4(heads=32, page_size=64, ctas=2, q_tile=4)
    mq_m2 = MultiQueryFusedMXFP4(
        heads=32, page_size=64, ctas=2, q_tile=8, fast_merge2=True
    )
    assert mq_m2.fast_merge2 is True
    assert _multiquery_dense_smem_bytes(32, 8) <= _MULTIQUERY_MAX_SMEM_BYTES
    mq_mg = MultiQueryFusedMXFP4(
        heads=32, page_size=64, ctas=16, q_tile=4, merge_splits=2
    )
    mh_dec = MultiQueryHierarchicalMXFP4(heads=32, page_size=64, ctas=2, q_tile=4)

    specs = [
        (
            "mq_fused_local",
            mq_dec.local,
            (
                _p(Uint8),
                _p(Uint8),
                _p(BFloat16),
                _p(Uint8),
                _p(Int32),
                _p(Int32),
                _p(Int32),
                _p(Int32),
                _p(Int32),
                _p(Float32),
                _p(Int32),
                _p(Uint16),
                _p(Int32),
                _p(Int32),
                Int32(4),
                Int32(65536),
                Int32(1024),
                Int64(1024),
                Int64(64 * 68),
                Int64(1024),
                Int32(0),
                Int32(1),
                stream,
            ),
            6,
        ),
        (
            "mq_fused_merge_fast2",
            mq_m2.merge,
            (
                _p(Int32),
                _p(Float32),
                _p(Int32),
                _p(Uint16),
                _p(Int32),
                Int32(8),
                stream,
            ),
            4,
        ),
        (
            "mq_fused_merge_general",
            mq_mg.merge,
            (
                _p(Int32),
                _p(Float32),
                _p(Int32),
                _p(Uint16),
                _p(Int32),
                Int32(4),
                stream,
            ),
            6,
        ),
        (
            "mq_hier_local",
            mh_dec.local,
            (
                _p(Uint8),
                _p(Uint8),
                _p(BFloat16),
                _p(Uint8),
                _p(Int32),
                _p(Int32),
                _p(Int32),
                _p(Int32),
                _p(Int32),
                _p(Float32),
                _p(Int32),
                _p(Uint16),
                _p(Int32),
                _p(Uint16),
                _p(Int32),
                Int32(4),
                Int32(65536),
                Int32(1024),
                Int64(1024),
                Int64(64 * 68),
                Int64(1024),
                Int64(8192),
                Int32(0),
                Int32(1),
                stream,
            ),
            4,
        ),
    ]

    with tempfile.TemporaryDirectory(prefix="w164_sass_test_") as tmp:
        for name, fn, fn_args, expected_min_popc in specs:
            sub = Path(tmp) / name
            sub.mkdir()
            cute.compile(fn, *fn_args, options=f"--keep-cubin --dump-dir={sub}")
            cubins = sorted(sub.glob("*.cubin"))
            assert cubins, f"no cubin dumped for {name}"
            dis = subprocess.check_output([nvdisasm, str(cubins[0])], text=True)
            res = subprocess.check_output(
                [cuobjdump, "--dump-resource-usage", str(cubins[0])], text=True
            )
            popc_cnt = len(re.findall(r"\bATOMS\.POPC\.INC\.32\b", dis))
            add_rz_cnt = len(re.findall(r"\bATOMS\.ADD\b[^\n;]*\bRZ\b", dis))
            m_reg = re.search(r"REG:(\d+)", res)
            m_stk = re.search(r"STACK:(\d+)", res)
            assert m_reg is not None
            regs = int(m_reg.group(1))
            stk = int(m_stk.group(1)) if m_stk else 0
            assert popc_cnt >= expected_min_popc, (
                f"{name}: expected >= {expected_min_popc} ATOMS.POPC.INC.32, got {popc_cnt}"
            )
            assert add_rz_cnt == 0, (
                f"{name}: found {add_rz_cnt} non-coalesced ATOMS.ADD RZ instructions"
            )
            assert regs <= 64, f"{name}: REG={regs} > 64"
            assert stk <= 16, f"{name}: STK={stk} > 16"


class _RadixHeadroomProbe:
    """Minimal harness driving production _radix_select_u16_to_slots with > 65,535 equal keys."""

    def __init__(self, hist_banks: int):
        self.hist_banks = int(hist_banks)

    @cute.jit
    def __call__(
        self,
        vals_u16: cute.Pointer,
        out_slots: cute.Pointer,
        out_meta: cute.Pointer,
        n_total: Int32,
        stream,
    ):
        self.kernel(_flat(vals_u16), _flat(out_slots), _flat(out_meta), n_total).launch(
            grid=(1, 1, 1), block=(1024, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, vals_u16, out_slots_g, out_meta, n_total: Int32):
        tx_u, _, _ = cute.arch.thread_idx()
        tx = Int32(tx_u)
        smem = cutlass.utils.SmemAllocator()
        hist = smem.allocate_tensor(
            Int32, cute.make_layout((self.hist_banks * 256,)), byte_alignment=16
        )
        out_slots_s = smem.allocate_tensor(
            Int32, cute.make_layout((512,)), byte_alignment=16
        )
        scalars = smem.allocate_tensor(Int32, cute.make_layout((8,)), byte_alignment=16)
        sel_cnt, cutoff = _radix_select_u16_to_slots(
            vals_u16,
            Int64(0),
            n_total,
            512,
            tx,
            hist,
            out_slots_s,
            scalars,
            threads=1024,
            hist_banks=self.hist_banks,
            slots_u16=False,
        )
        if tx < Int32(512):
            out_slots_g[tx] = out_slots_s[tx] if tx < sel_cnt else Int32(-1)
        if tx == Int32(0):
            out_meta[0] = sel_cnt
            out_meta[1] = Int32(cutoff)


@pytest.mark.skipif(not _SM12X_AVAILABLE, reason="requires SM120 or SM121 GPU")
@pytest.mark.parametrize(
    "hist_banks,n_total",
    [(1, 65_664), (1, 70_000), (1, 270_000), (4, 262_272), (4, 270_000)],
)
def test_radix_select_u16_to_slots_exceeds_65535_same_bin_no_overflow(
    hist_banks: int, n_total: int
):
    """Prove u32 histogram handles > 65,535 (and > 4*65,535) identical-bin keys without wrap."""
    device = torch.device("cuda:0")
    # Fill all n_total elements with identical BF16 1.0 (0x3F80 -> 1 single bin > 65,535).
    vals = torch.full((n_total,), 1.0, dtype=torch.bfloat16, device=device)
    # Plant 128 strictly higher outliers across the full range [0, n_total).
    outliers = torch.linspace(
        17, n_total - 19, steps=128, dtype=torch.int64, device=device
    )
    vals[outliers] = torch.linspace(
        2.0, 8.0, steps=128, dtype=torch.bfloat16, device=device
    )
    vals_u16 = vals.view(torch.uint16).contiguous()

    out_slots = torch.full((512,), -1, dtype=torch.int32, device=device)
    out_meta = torch.zeros((2,), dtype=torch.int32, device=device)

    probe = _RadixHeadroomProbe(hist_banks=hist_banks)
    stream = current_cuda_stream()
    compiled = cute.compile(
        probe,
        make_ptr(Uint16, vals_u16.data_ptr(), cute.AddressSpace.gmem, assumed_align=2),
        make_ptr(Int32, out_slots.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Int32, out_meta.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
        Int32(n_total),
        stream,
    )
    compiled(
        make_ptr(Uint16, vals_u16.data_ptr(), cute.AddressSpace.gmem, assumed_align=2),
        make_ptr(Int32, out_slots.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Int32, out_meta.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
        Int32(n_total),
        stream,
    )
    torch.cuda.synchronize()

    sel_cnt = int(out_meta[0].item())
    cutoff_key = int(out_meta[1].item())
    # Positive BF16 1.0 (0x3F80) maps to ordered key 0x3F80 ^ 0x8000 = 0xBF80.
    expected_cutoff = 0x3F80 ^ 0x8000
    assert sel_cnt == 512, f"expected 512 selected slots, got {sel_cnt}"
    assert cutoff_key == expected_cutoff, (
        f"cutoff key {cutoff_key:#x} != expected {expected_cutoff:#x}"
    )
    slots_list = out_slots.cpu().tolist()
    assert len(set(slots_list)) == 512, "duplicate slots emitted"
    assert all(0 <= s < n_total for s in slots_list), "out-of-range slot emitted"
    outlier_set = set(outliers.cpu().tolist())
    assert outlier_set.issubset(set(slots_list)), (
        f"missing {len(outlier_set - set(slots_list))} strictly-above-cutoff outliers"
    )


@pytest.mark.skipif(not _SM12X_AVAILABLE, reason="requires SM120 or SM121 GPU")
@pytest.mark.parametrize("hierarchical", [False, True])
@pytest.mark.parametrize("dist", ["all_equal", "skewed_outliers"])
def test_multiquery_mxfp4_skewed_and_all_equal_exact_parity(
    hierarchical: bool, dist: str
):
    """Exact bit-for-bit parity under worst-case single-bin collision and skewed scores."""
    from tests.experimental.b12x.attention.test_mxfp4_multiquery import (
        _assert_hierarchical_exact,
        _assert_topk512_exact,
        _reference_scores,
    )

    device = torch.device("cuda:0")
    rows, num_reqs, heads, page_size = 16, 4, 32, 64
    width = 16384
    page_width = width // page_size
    page_bytes = api.index_mxfp4_page_bytes(page_size)

    q_mxfp4 = torch.full((rows, heads, 64), 0x22, dtype=torch.uint8, device=device)
    q_scales = torch.full((rows, heads, 4), 127, dtype=torch.uint8, device=device)
    query_weights = torch.full((rows, heads), 0.5, dtype=torch.bfloat16, device=device)
    pool = torch.empty((page_width, page_bytes), dtype=torch.uint8, device=device)
    pool[:, : page_size * 64].fill_(0x22)
    pool[:, page_size * 64 :].fill_(127)

    if dist == "skewed_outliers":
        # Plant 300 high-scoring outlier tokens spread across pages to force
        # mid-loop trims with a sharp cutoff + large tie bucket at the boundary.
        g = torch.Generator(device=device).manual_seed(164)
        hot_pages = torch.randperm(page_width, generator=g, device=device)[:24]
        pool[hot_pages, page_size * 64 : page_size * 68] = torch.randint(
            128, 132, (24, page_size * 4), dtype=torch.uint8, device=device, generator=g
        )

    page_table = (
        torch.arange(page_width, dtype=torch.int32, device=device)
        .unsqueeze(0)
        .expand(num_reqs, -1)
        .contiguous()
    )
    request_ids = torch.arange(
        num_reqs, dtype=torch.int32, device=device
    ).repeat_interleave(rows // num_reqs)
    cache_lengths = torch.full((rows,), width, dtype=torch.int32, device=device)
    active_width = torch.tensor([width], dtype=torch.int32, device=device)
    out_i = torch.full((rows, 512), -7, dtype=torch.int32, device=device)
    out_v = torch.full((rows, 512), 123.0, dtype=torch.float32, device=device)

    caps = api.Caps(
        device=device,
        num_q_heads=heads,
        max_q_rows=rows,
        max_page_table_width=page_width,
        topk=512,
        page_size=page_size,
        cache_format="mxfp4",
        mode="decode",
        candidate_topk_blocks=2048 if hierarchical else 0,
    )
    arguments = dict(
        q_mxfp4=q_mxfp4,
        q_scales=q_scales,
        query_weights=query_weights,
        index_k_cache=pool,
        page_table=page_table,
        cache_lengths=cache_lengths,
        active_width=active_width,
        output_indices=out_i,
        output_scores=out_v,
    )
    if hierarchical:
        cand_out = torch.full((rows, 16384), -9, dtype=torch.int32, device=device)
        cand_len = torch.full((rows,), -1, dtype=torch.int32, device=device)
        arguments["candidate_output"] = cand_out
        arguments["candidate_output_lengths"] = cand_len

    with PreparationSession(
        device=device, autotune=False, compile_workers=1
    ) as session:
        plan = api.plan(caps, invocation=api.invocation_from_tensors(caps, **arguments))
        retained = []

        def prepare(state):
            (spec,) = state.layout.scratch_specs()
            scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
            scratch.fill_(0xA5)
            binding = state.bind(scratch=scratch, request_ids=request_ids, **arguments)
            retained.append((state, binding, scratch))
            return PreparedCall(
                run=lambda: state.run(binding), owners=(binding, scratch)
            )

        session.prepare(
            (plan.request(name=f"popc_{hierarchical}_{dist}", prepare_call=prepare),)
        )
        state, binding, _ = retained[0]
        session.freeze()
        state.run(binding)
        torch.cuda.synchronize()

    if hierarchical:
        assert state.multiquery_hierarchical is not None
    else:
        assert state.multiquery_dense is not None

    ref = _reference_scores(
        q_mxfp4,
        q_scales,
        query_weights,
        pool,
        page_table,
        cache_lengths,
        width,
        page_size,
        width=width,
        row_to_req=request_ids,
    )
    _assert_topk512_exact(out_i, out_v, ref)
    if hierarchical:
        _assert_hierarchical_exact(cand_out, cand_len, ref, cache_lengths, width)


@pytest.mark.skipif(not _SM12X_AVAILABLE, reason="requires SM120 or SM121 GPU")
@pytest.mark.parametrize("dist", ["all_equal", "skewed_outliers"])
def test_multiquery_mxfp4_fast_merge2_exact_parity(dist: str):
    """Verify live 512-thread fast_merge2 inline histogram under all-equal and skewed inputs."""
    from b12x.attention.dsa_indexer._mxfp4_tuning import default_fused_config
    from b12x.attention.dsa_indexer._preparation import _query
    from b12x.attention.dsa_indexer._tuning import DsaIndexerConfig
    from b12x.preparation.device import detect_device
    from tests.experimental.b12x.attention.test_mxfp4_multiquery import (
        _assert_topk512_exact,
        _reference_scores,
    )

    device = torch.device("cuda:0")
    # rows=128 stays in [64, 4*sms] across SM120/SM121/SM103 GPUs so
    # multiquery_q_tile naturally picks q_tile=8 while ctas_per_row=2 selects
    # (q_tile=8, ctas=2, merge_splits=1 -> fast_merge2=True).
    rows, heads, page_size = 128, 32, 64
    width = 4096
    page_width = width // page_size
    page_bytes = api.index_mxfp4_page_bytes(page_size)

    assert (
        MultiQueryFusedMXFP4(
            heads=heads, page_size=page_size, ctas=2, q_tile=8, merge_splits=1
        ).fast_merge2
        is True
    )

    q_mxfp4 = torch.full((rows, heads, 64), 0x22, dtype=torch.uint8, device=device)
    q_scales = torch.full((rows, heads, 4), 127, dtype=torch.uint8, device=device)
    query_weights = torch.full((rows, heads), 0.5, dtype=torch.bfloat16, device=device)
    pool = torch.empty((page_width, page_bytes), dtype=torch.uint8, device=device)
    pool[:, : page_size * 64].fill_(0x22)
    pool[:, page_size * 64 :].fill_(127)

    if dist == "skewed_outliers":
        # Plant 3 hot pages in each CTA's 2048-token half (384 hot tokens total < 512)
        # so both CTAs emit 512 partials (on=1024 > 512) mixing strictly-above-cutoff
        # outliers with a large tie bucket inside fast_merge2's 2-pass inline histogram.
        g = torch.Generator(device=device).manual_seed(178)
        half_pages = page_width // 2
        hot_lo = torch.randperm(half_pages, generator=g, device=device)[:3]
        hot_hi = half_pages + torch.randperm(half_pages, generator=g, device=device)[:3]
        hot_pages = torch.cat((hot_lo, hot_hi))
        pool[hot_pages, page_size * 64 : page_size * 68] = torch.randint(
            128, 132, (6, page_size * 4), dtype=torch.uint8, device=device, generator=g
        )

    page_table = (
        torch.arange(page_width, dtype=torch.int32, device=device)
        .unsqueeze(0)
        .contiguous()
    )
    cache_lengths = torch.full((rows,), width, dtype=torch.int32, device=device)
    active_width = torch.tensor([width], dtype=torch.int32, device=device)
    out_i = torch.full((rows, 512), -7, dtype=torch.int32, device=device)
    out_v = torch.full((rows, 512), 123.0, dtype=torch.float32, device=device)

    caps = api.Caps(
        device=device,
        num_q_heads=heads,
        max_q_rows=rows,
        max_page_table_width=page_width,
        topk=512,
        page_size=page_size,
        cache_format="mxfp4",
        mode="prefill",
    )
    arguments = dict(
        q_mxfp4=q_mxfp4,
        q_scales=q_scales,
        query_weights=query_weights,
        index_k_cache=pool,
        page_table=page_table,
        cache_lengths=cache_lengths,
        active_width=active_width,
        output_indices=out_i,
        output_scores=out_v,
    )
    invocation = api.invocation_from_tensors(caps, **arguments)
    query = _query(caps, invocation)
    override = DsaIndexerConfig(
        backend="native",
        mxfp4=default_fused_config(
            query, detect_device(device).identity, ctas_per_row=2
        ),
    )

    with PreparationSession(
        device=device, autotune=False, compile_workers=1
    ) as session:
        plan = api.plan(caps, invocation=invocation, override=override)
        retained = []

        def prepare(state):
            (spec,) = state.layout.scratch_specs()
            scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
            scratch.fill_(0xA5)
            binding = state.bind(scratch=scratch, **arguments)
            retained.append((state, binding, scratch))
            return PreparedCall(
                run=lambda: state.run(binding), owners=(binding, scratch)
            )

        session.prepare(
            (plan.request(name=f"fast_merge2_{dist}", prepare_call=prepare),)
        )
        state, binding, _ = retained[0]
        session.freeze()
        state.run(binding)
        torch.cuda.synchronize()

    assert state.multiquery_dense == (8, 2), (
        f"expected (q_tile=8, ctas=2), got {state.multiquery_dense}"
    )
    assert state.programs.facts.get("multiquery_merge_splits") == 1
    assert state.programs.merge is not None

    sample_rows = [0, 1, 7, 8, 63, 64, 126, 127]
    ref = _reference_scores(
        q_mxfp4[sample_rows],
        q_scales[sample_rows],
        query_weights[sample_rows],
        pool,
        page_table,
        cache_lengths[sample_rows],
        width,
        page_size,
        width=width,
    )
    _assert_topk512_exact(out_i[sample_rows], out_v[sample_rows], ref)
