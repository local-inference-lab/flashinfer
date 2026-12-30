"""Tests for SM121 direct MultiQueryHierarchicalMXFP4 unlock and streaming fallback."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from b12x._lib.utils.device import limit_active_sm_count
from b12x.attention import dsa_indexer
from b12x.attention.dsa_indexer._mxfp4_preparation import (
    _multiquery_hierarchical_eligible,
    _multiquery_hierarchical_spec,
)
from b12x.attention.dsa_indexer._mxfp4_tuning import (
    MAX_MQ_HIER_BLOCKS,
    configuration_values,
    default_ctas,
    default_fused_config,
    multiquery_ctas,
    multiquery_q_tile,
)
from b12x.attention.dsa_indexer._tuning import TUNING as DSA_TUNING
from b12x.preparation import (
    DeviceIdentity,
    FrozenMapping,
    PreparationSession,
    PreparedCall,
    detect_device,
)
from b12x.preparation._efficiency import AutotuneEffort

from ..conftest import require_b12x


def _hier_query(
    *,
    rows: int,
    width: int,
    single_row_page_table: bool = True,
    broadcast_page_table: bool = False,
    explicit_request_pt: bool = False,
    max_kv_len: int = 0,
    effort: AutotuneEffort = AutotuneEffort.DEFAULT,
):
    num_pages = width // 64
    caps = dsa_indexer.Caps(
        device="cpu",
        num_q_heads=32,
        max_q_rows=rows,
        max_page_table_width=num_pages,
        topk=512,
        mode="decode" if rows <= 16 else "prefill",
        page_size=64,
        cache_format="mxfp4",
        candidate_topk_blocks=2048,
        max_candidates=0,
        max_kv_len=max_kv_len,
    )
    base_q = dsa_indexer.plan(caps).query
    operands = dict(base_q.operands)
    if broadcast_page_table:
        operands["page_table"] = FrozenMapping(
            {
                "shape": (rows, num_pages),
                "strides": (0, 1),
                "dtype": "int32",
                "alignment": 16,
            }
        )
    else:
        pt_rows = 1 if single_row_page_table else rows
        operands["page_table"] = FrozenMapping(
            {
                "shape": (pt_rows, num_pages),
                "strides": (num_pages, 1),
                "dtype": "int32",
                "alignment": 16,
            }
        )
    if explicit_request_pt:
        operands["request_ids"] = FrozenMapping(
            {"shape": (rows,), "dtype": "int32", "alignment": 16}
        )
    return replace(
        base_q,
        operands=FrozenMapping(operands),
        autotune_effort=effort,
        active_sm_count=0,
    )


@pytest.mark.parametrize("sm_count", (32, 40, 44, 48))
@pytest.mark.parametrize("width", (8192, 16384, 32768, 65536, 131072, 262144, 524288))
@pytest.mark.parametrize("rows", (1, 2, 4, 8))
def test_sm121_small_q_routes_to_direct_multiquery_hierarchical(
    sm_count: int, width: int, rows: int
) -> None:
    """Within 1M / 128 MiB capacity, SM121 routes small-Q hierarchical queries to direct MQ."""
    dev = DeviceIdentity(
        vendor="nvidia",
        compute_capability=(12, 1),
        sm_count=sm_count,
        product_name="nvidia gb10",
    )
    for effort in (AutotuneEffort.OFF, AutotuneEffort.DEFAULT, AutotuneEffort.AUDIT):
        q_single = _hier_query(
            rows=rows, width=width, single_row_page_table=True, effort=effort
        )
        assert _multiquery_hierarchical_eligible(q_single, dev)
        cfg = DSA_TUNING.default_config(q_single, dev)
        assert cfg.mxfp4 is not None
        assert cfg.mxfp4.ctas_per_row == default_ctas(rows, width, sm_count)
        DSA_TUNING.validate_config(q_single, cfg, dev)
        choices = [choice for _, choice in DSA_TUNING.choices(q_single, dev)]
        if effort == AutotuneEffort.OFF:
            assert choices == [cfg]
        else:
            assert cfg in choices
        spec = _multiquery_hierarchical_spec(q_single, cfg, dev, sms=sm_count)
        assert spec is not None
        qt, ctas, max_blocks = spec
        expected_qt = 1 if rows == 1 else rows
        assert qt == expected_qt
        assert max_blocks == (width + 7) // 8
        assert ctas == multiquery_ctas(
            rows, width, sm_count, qt, hierarchical=True, compute_capability=(12, 1)
        )


def test_sm121_mq_hierarchical_cta_caps_for_groups1() -> None:
    """SM121 single-group hierarchical caps: q_tile=1 stays <=32, q_tile>=4 unlocks 48 at >=32K."""
    # R=1 (q_tile=1): cap at 32 across all widths on 48 SMs.
    assert (
        multiquery_q_tile(
            1, 32, width=65536, hierarchical=True, sms=48, compute_capability=(12, 1)
        )
        == 1
    )
    assert (
        multiquery_ctas(1, 16384, 48, 1, hierarchical=True, compute_capability=(12, 1))
        == 32
    )
    assert (
        multiquery_ctas(1, 32768, 48, 1, hierarchical=True, compute_capability=(12, 1))
        == 32
    )
    assert (
        multiquery_ctas(1, 131072, 48, 1, hierarchical=True, compute_capability=(12, 1))
        == 32
    )
    assert (
        multiquery_ctas(1, 262144, 48, 1, hierarchical=True, compute_capability=(12, 1))
        == 32
    )

    # R=4 / R=8 (q_tile=4/8): unlock full 48 SMs from 32K upward.
    assert (
        multiquery_ctas(4, 16384, 48, 4, hierarchical=True, compute_capability=(12, 1))
        == 32
    )
    assert (
        multiquery_ctas(4, 32768, 48, 4, hierarchical=True, compute_capability=(12, 1))
        == 48
    )
    assert (
        multiquery_ctas(4, 65536, 48, 4, hierarchical=True, compute_capability=(12, 1))
        == 48
    )
    assert (
        multiquery_ctas(8, 32768, 48, 8, hierarchical=True, compute_capability=(12, 1))
        == 48
    )
    assert (
        multiquery_ctas(8, 65536, 48, 8, hierarchical=True, compute_capability=(12, 1))
        == 48
    )
    assert (
        multiquery_ctas(8, 131072, 48, 8, hierarchical=True, compute_capability=(12, 1))
        == 48
    )

    # Multi-group (C=2..8) stays wave-aligned (48 // groups).
    assert (
        multiquery_ctas(16, 65536, 48, 8, hierarchical=True, compute_capability=(12, 1))
        == 24
    )
    assert (
        multiquery_ctas(32, 65536, 48, 8, hierarchical=True, compute_capability=(12, 1))
        == 12
    )
    assert (
        multiquery_ctas(64, 65536, 48, 8, hierarchical=True, compute_capability=(12, 1))
        == 6
    )


@pytest.mark.parametrize("rows", (1, 2, 4))
def test_sm121_streaming_fallback_above_1m_retains_cta_cap(rows: int) -> None:
    """Queries exceeding 1M context fall back to streaming HierarchicalFusedMXFP4 with #740 cap."""
    dev = DeviceIdentity(
        vendor="nvidia",
        compute_capability=(12, 1),
        sm_count=48,
        product_name="nvidia gb10",
    )
    width_over_1m = (MAX_MQ_HIER_BLOCKS + 1024) * 8  # > 1M tokens -> streaming fallback
    q_single = _hier_query(rows=rows, width=width_over_1m, single_row_page_table=True)
    q_bcast = _hier_query(
        rows=rows,
        width=width_over_1m,
        single_row_page_table=False,
        broadcast_page_table=True,
    )
    assert not _multiquery_hierarchical_eligible(q_single, dev)
    assert not _multiquery_hierarchical_eligible(q_bcast, dev)
    cfg_single = default_fused_config(q_single, dev)
    cfg_bcast = default_fused_config(q_bcast, dev)
    assert cfg_single == cfg_bcast
    assert cfg_single.ctas_per_row == min(default_ctas(rows, width_over_1m, 48), 16)
    assert cfg_single.ctas_per_row in configuration_values(q_single, dev, sms=48)

    # Short-context graph over a >1M static KV pool exercises #740's width <= 32768 cap=8 arm.
    q_short = _hier_query(
        rows=rows,
        width=width_over_1m,
        single_row_page_table=True,
        max_kv_len=16384,
    )
    assert not _multiquery_hierarchical_eligible(q_short, dev)
    assert default_fused_config(q_short, dev).ctas_per_row == min(
        default_ctas(rows, 16384, 48), 8
    )


@pytest.mark.parametrize("rows", (1, 4, 8))
def test_sm121_in_capacity_short_graph_retains_default_in_choices(rows: int) -> None:
    """In-capacity short-context graphs (e.g. max_kv_len=16K over a 256K pool) keep default in choices."""
    dev = DeviceIdentity(
        vendor="nvidia",
        compute_capability=(12, 1),
        sm_count=48,
        product_name="nvidia gb10",
    )
    q_off = _hier_query(
        rows=rows,
        width=262144,
        single_row_page_table=True,
        max_kv_len=16384,
        effort=AutotuneEffort.OFF,
    )
    assert _multiquery_hierarchical_eligible(q_off, dev)
    expected_ctas = default_ctas(rows, 16384, 48)
    default_cfg = DSA_TUNING.default_config(q_off, dev)
    assert default_cfg.mxfp4 is not None
    assert default_cfg.mxfp4.ctas_per_row == expected_ctas
    assert expected_ctas in configuration_values(q_off, dev, sms=48)
    DSA_TUNING.validate_config(q_off, default_cfg, dev)
    assert [c for _, c in DSA_TUNING.choices(q_off, dev)] == [default_cfg]
    for effort in (AutotuneEffort.DEFAULT, AutotuneEffort.AUDIT):
        q_eff = replace(q_off, autotune_effort=effort)
        assert default_cfg in [c for _, c in DSA_TUNING.choices(q_eff, dev)]


def test_non_sm121_regimes_unchanged() -> None:
    """SM120/SM103 (including low-SM Green Context profiles) and >64-SM SM121 remain unchanged."""
    for cap, sm_count in [((12, 0), 170), ((12, 0), 188), ((10, 3), 148)]:
        dev = DeviceIdentity(
            vendor="nvidia",
            compute_capability=cap,
            sm_count=sm_count,
            product_name="mock",
        )
        for rows in (1, 2, 4):
            for width in (8192, 65536, 131072):
                q = _hier_query(rows=rows, width=width, single_row_page_table=True)
                cfg = default_fused_config(q, dev)
                assert cfg.ctas_per_row == default_ctas(rows, width, sm_count)
                assert _multiquery_hierarchical_eligible(q, dev) is (cap == (12, 0))

    # Non-SM121 low-SM (33..63) profiles (e.g. Green Context / reserve_sms) preserve prior
    # min(wave, 48 if width >= 131072 else 32) fallback without triggering SM121 overrides.
    for cap in ((12, 0), (10, 3), None):
        assert (
            multiquery_ctas(1, 131072, 40, 1, hierarchical=True, compute_capability=cap)
            == 40
        )
        assert (
            multiquery_ctas(4, 65536, 40, 4, hierarchical=True, compute_capability=cap)
            == 32
        )
        assert (
            multiquery_ctas(8, 65536, 40, 8, hierarchical=True, compute_capability=cap)
            == 32
        )
        assert (
            multiquery_ctas(4, 131072, 40, 4, hierarchical=True, compute_capability=cap)
            == 40
        )

    dev_96 = DeviceIdentity(
        vendor="nvidia",
        product_name="NVIDIA GB10-96",
        compute_capability=(12, 1),
        sm_count=96,
    )
    width_over_1m = (MAX_MQ_HIER_BLOCKS + 1024) * 8
    q_over = _hier_query(rows=1, width=width_over_1m, single_row_page_table=True)
    assert default_fused_config(q_over, dev_96).ctas_per_row == default_ctas(
        1, width_over_1m, 96
    )


@pytest.mark.parametrize("active_sms", (None, 40))
@pytest.mark.parametrize(
    ("rows", "width"), [(1, 16384), (1, 65536), (4, 32768), (8, 65536)]
)
@torch.inference_mode()
def test_sm121_direct_mq_hierarchical_cuda_parity_and_cudagraph(
    active_sms: int | None, rows: int, width: int
) -> None:
    """Direct SM121 MultiQueryHierarchicalMXFP4 matches exact reference and captures into CUDAGraph."""
    device = require_b12x()
    if torch.cuda.get_device_capability(device) != (12, 1):
        pytest.skip("SM121-specific direct MultiQueryHierarchicalMXFP4 test")
    from .test_mxfp4_multiquery import (
        _assert_hierarchical_exact,
        _assert_topk512_exact,
        _reference_scores,
    )

    page_size = 64
    num_pages = width // page_size
    page_bytes = dsa_indexer.index_mxfp4_page_bytes(page_size)
    gen = torch.Generator(device="cpu").manual_seed(9100 + rows * 100 + width)
    pool = torch.empty((num_pages, page_bytes), dtype=torch.uint8, device=device)
    keys = torch.randn((width, 128), generator=gen, dtype=torch.bfloat16).to(device)
    slots = torch.arange(width, dtype=torch.int64, device=device)
    q = torch.randn((rows, 32, 128), generator=gen, dtype=torch.bfloat16).to(device)
    packed = torch.empty((rows, 32, 64), dtype=torch.uint8, device=device)
    scales = torch.empty((rows, 32, 4), dtype=torch.uint8, device=device)
    weights = (torch.randn((rows, 32), generator=gen, dtype=torch.bfloat16) / 64).to(
        device
    )
    out_i = torch.empty((rows, 512), dtype=torch.int32, device=device)
    out_v = torch.empty((rows, 512), dtype=torch.float32, device=device)
    cand_out = torch.full((rows, 16384), -1, dtype=torch.int32, device=device)
    cand_len = torch.zeros((rows,), dtype=torch.int32, device=device)
    page_table = torch.arange(num_pages, dtype=torch.int32, device=device)[None]
    lengths = torch.full((rows,), width, dtype=torch.int32, device=device)
    active_width = torch.tensor([width], dtype=torch.int32, device=device)

    with limit_active_sm_count(active_sms, device=device):
        dev_id = detect_device(device).identity
        caps = dsa_indexer.Caps(
            device=device,
            num_q_heads=32,
            max_q_rows=rows,
            max_page_table_width=num_pages,
            topk=512,
            mode="decode",
            page_size=page_size,
            cache_format="mxfp4",
            candidate_topk_blocks=2048,
            max_candidates=0,
        )
        inv = dsa_indexer.invocation_from_tensors(
            caps,
            q_mxfp4=packed,
            q_scales=scales,
            query_weights=weights,
            index_k_cache=pool,
            page_table=page_table,
            cache_lengths=lengths,
            active_width=active_width,
            output_indices=out_i,
            output_scores=out_v,
            candidate_output=cand_out,
            candidate_output_lengths=cand_len,
        )
        decl = dsa_indexer.plan(caps, invocation=inv)
        retained = []

        def _prime(state):
            state.write_index_keys(keys, index_k_cache=pool, slot_mapping=slots)
            state.quantize_query(q, q_mxfp4=packed, q_scales=scales)
            (spec,) = state.layout.scratch_specs()
            sc = torch.empty(spec.shape, dtype=spec.dtype, device=device)
            b = state.bind(
                scratch=sc,
                q_mxfp4=packed,
                q_scales=scales,
                query_weights=weights,
                index_k_cache=pool,
                page_table=page_table,
                cache_lengths=lengths,
                active_width=active_width,
                output_indices=out_i,
                output_scores=out_v,
                candidate_output=cand_out,
                candidate_output_lengths=cand_len,
            )
            retained.append((state, b, sc))
            return PreparedCall(run=lambda: state.run(b), owners=(b, sc))

        with PreparationSession(
            device=device, autotune=False, compile_workers=1
        ) as session:
            session.prepare((decl.request(name="sm121_mq", prepare_call=_prime),))
            state, binding, _ = retained[0]
            assert state.multiquery_hierarchical is not None
            expected_qt = 1 if rows == 1 else rows
            assert state.multiquery_hierarchical[0] == expected_qt
            assert state.multiquery_hierarchical[1] == multiquery_ctas(
                rows,
                width,
                dev_id.sm_count,
                expected_qt,
                hierarchical=True,
                compute_capability=(12, 1),
            )
            # Direct eager run + CUDAGraph capture/replay parity
            state.run(binding)
            torch.cuda.synchronize(device)
            eager_i, eager_v = out_i.clone(), out_v.clone()
            eager_c, eager_l = cand_out.clone(), cand_len.clone()

            out_i.zero_()
            out_v.fill_(float("nan"))
            cand_out.fill_(-1)
            cand_len.zero_()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                state.run(binding)
            graph.replay()
            torch.cuda.synchronize(device)
            assert torch.equal(
                torch.sort(out_v, dim=-1).values,
                torch.sort(eager_v, dim=-1).values,
            )
            assert torch.equal(cand_len, eager_l)
            for row in range(rows):
                n = int(cand_len[row].item())
                s_graph = set(cand_out[row, :n].tolist())
                s_eager = set(eager_c[row, :n].tolist())
                assert len(s_graph & s_eager) / max(1, n) >= 0.995

    # Full exact CPU reference check on smaller widths (fast & deterministic)
    if width <= 32768:
        ref = _reference_scores(
            packed,
            scales,
            weights,
            pool,
            page_table,
            lengths,
            width,
            page_size,
            width=width,
        )
        _assert_topk512_exact(out_i, out_v, ref)
        _assert_hierarchical_exact(cand_out, cand_len, ref, lengths, width)
    else:
        assert torch.all(cand_len == 2048 * 8)
        assert torch.isfinite(out_v).all()
