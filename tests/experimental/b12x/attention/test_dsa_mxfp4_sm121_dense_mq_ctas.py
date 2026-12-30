"""CPU policy and SM121 GPU parity tests for dense multi-query MXFP4 CTA cap."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from b12x.attention import dsa_indexer as api
from b12x.attention.dsa_indexer import _mxfp4_preparation, _mxfp4_tuning, _tuning
from b12x.preparation import (
    DeviceIdentity,
    FrozenMapping,
    PreparationSession,
    PreparedCall,
)


def _dense_mq_query(
    *,
    rows: int,
    width: int,
    heads: int = 32,
    page_size: int = 64,
    autotune_effort: str = "default",
) -> _tuning.DsaIndexerQuery:
    page_width = width // page_size
    caps = api.Caps(
        device="cpu",
        num_q_heads=heads,
        max_q_rows=rows,
        max_page_table_width=page_width,
        topk=512,
        page_size=page_size,
        cache_format="mxfp4",
        mode="decode",
    )
    base_q = api.plan(caps).query
    operands = dict(base_q.operands)
    operands["page_table"] = FrozenMapping(
        {
            "shape": (1, page_width),
            "strides": (page_width, 1),
            "dtype": "int32",
            "alignment": 16,
        }
    )
    operands["request_ids"] = FrozenMapping(
        {
            "shape": (rows,),
            "strides": (1,),
            "dtype": "int32",
            "alignment": 16,
        }
    )
    return replace(
        base_q,
        operands=FrozenMapping(operands),
        autotune_effort=autotune_effort,
    )


def test_sm121_dense_multiquery_ctas_bounds_and_non_sm121_invariance() -> None:
    """SM121 dense single-group multi-query unlocks full active SM count for
    q_tile >= 4 and width >= 65536 while keeping shorter widths, q_tile < 4,
    multi-group shapes, and non-SM121 low-SM devices at prior caps.
    """
    # Unlocked SM121 regime: q_tile in {4, 8}, width >= 65536, across 40/44/48-SM variants.
    for sms in (40, 44, 48):
        for rows, qt in ((4, 4), (8, 8)):
            for width in (65536, 131072, 262144):
                assert (
                    _mxfp4_tuning.multiquery_ctas(
                        rows, width, sms, qt, compute_capability=(12, 1)
                    )
                    == sms
                )

    # Guarded exclusions on SM121 stay capped at 32.
    assert (
        _mxfp4_tuning.multiquery_ctas(2, 32768, 48, 2, compute_capability=(12, 1)) == 32
    )
    assert (
        _mxfp4_tuning.multiquery_ctas(2, 65536, 48, 2, compute_capability=(12, 1)) == 32
    )
    assert (
        _mxfp4_tuning.multiquery_ctas(2, 131072, 48, 2, compute_capability=(12, 1))
        == 32
    )
    assert (
        _mxfp4_tuning.multiquery_ctas(4, 16384, 48, 4, compute_capability=(12, 1)) == 32
    )
    assert (
        _mxfp4_tuning.multiquery_ctas(4, 32768, 48, 4, compute_capability=(12, 1)) == 32
    )
    assert (
        _mxfp4_tuning.multiquery_ctas(8, 16384, 48, 8, compute_capability=(12, 1)) == 32
    )
    assert (
        _mxfp4_tuning.multiquery_ctas(8, 32768, 48, 8, compute_capability=(12, 1)) == 32
    )

    # Multi-group (groups >= 2) stays wave-aligned (sms // groups).
    assert (
        _mxfp4_tuning.multiquery_ctas(16, 65536, 48, 8, compute_capability=(12, 1))
        == 24
    )
    assert (
        _mxfp4_tuning.multiquery_ctas(32, 65536, 48, 8, compute_capability=(12, 1))
        == 12
    )

    # Non-SM121 low-SM devices (SM120 Green Context / None) stay capped at 32.
    for cc in ((12, 0), (10, 3), None):
        for rows, qt in ((4, 4), (8, 8)):
            for width in (65536, 131072):
                assert (
                    _mxfp4_tuning.multiquery_ctas(
                        rows, width, 48, qt, compute_capability=cc
                    )
                    == 32
                )


def test_sm121_dense_mq_spec_and_tuning_choices_align() -> None:
    """_multiquery_dense_spec and TUNING.choices propagate compute_capability
    and keep default_config inside choices across off/default/audit efforts.
    """
    sm121_48 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
    sm121_40 = DeviceIdentity("nvidia", (12, 1), 40, "NVIDIA GB10 40SM")
    sm120_48 = DeviceIdentity("nvidia", (12, 0), 48, "NVIDIA RTX 5090 GC48")

    for rows, expected_qt in ((4, 4), (8, 8)):
        q64k = _dense_mq_query(rows=rows, width=65536)
        cfg_48 = _tuning.TUNING.default_config(q64k, sm121_48)
        cfg_40 = _tuning.TUNING.default_config(q64k, sm121_40)
        cfg_120 = _tuning.TUNING.default_config(q64k, sm120_48)
        assert _mxfp4_preparation._multiquery_dense_spec(q64k, cfg_48, sm121_48) == (
            expected_qt,
            48,
        )
        assert _mxfp4_preparation._multiquery_dense_spec(q64k, cfg_40, sm121_40) == (
            expected_qt,
            40,
        )
        assert _mxfp4_preparation._multiquery_dense_spec(q64k, cfg_120, sm120_48) == (
            expected_qt,
            32,
        )

        # Shorter width (32K) stays at 32 even on SM121.
        q32k = _dense_mq_query(rows=rows, width=32768)
        cfg_32k = _tuning.TUNING.default_config(q32k, sm121_48)
        assert _mxfp4_preparation._multiquery_dense_spec(q32k, cfg_32k, sm121_48) == (
            expected_qt,
            32,
        )

        for effort in ("off", "default", "audit"):
            q = replace(q64k, autotune_effort=effort)
            for dev in (sm121_48, sm121_40, sm120_48):
                default_cfg = _tuning.TUNING.default_config(q, dev)
                _tuning.TUNING.validate_config(q, default_cfg, dev)
                choices = [cfg for _, cfg in _tuning.TUNING.choices(q, dev)]
                assert default_cfg in choices


@pytest.mark.parametrize("rows", (4, 8))
def test_sm121_dense_mq_default_full_sm_parity_and_cuda_graph(rows: int) -> None:
    """On SM121, default dense multi-query MXFP4 at W=65536 launches full active
    SM CTAs, matches exact topk-512 reference, and replays cleanly in CUDAGraph.
    """
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 1):
        pytest.skip("SM121 CUDA device required")

    from b12x._lib.utils.device import get_active_sm_count
    from tests.experimental.b12x.attention.test_mxfp4_multiquery import (
        _assert_topk512_exact,
        _make_mxfp4_inputs,
        _reference_scores,
    )

    device = torch.device("cuda", torch.cuda.current_device())
    active_sms = int(get_active_sm_count(device))
    heads, page_size, width = 32, 64, 65536
    page_width = width // page_size
    pool_pages = page_width + 4

    q_mxfp4, q_scales, query_weights, pool = _make_mxfp4_inputs(
        rows=rows,
        heads=heads,
        width=width,
        page_size=page_size,
        pool_pages=pool_pages,
        seed=7100 + rows,
        device=device,
    )
    page_table = torch.arange(page_width, dtype=torch.int32, device=device).reshape(
        1, page_width
    )
    request_ids = torch.zeros((rows,), dtype=torch.int32, device=device)
    cache_lengths = torch.full((rows,), width - 17, dtype=torch.int32, device=device)
    active_width = torch.tensor([width - 5], dtype=torch.int32, device=device)
    out_i = torch.full((rows, 512), -7, dtype=torch.int32, device=device)
    out_v = torch.full((rows, 512), float("nan"), dtype=torch.float32, device=device)

    caps = api.Caps(
        device=device,
        num_q_heads=heads,
        max_q_rows=rows,
        max_page_table_width=page_width,
        topk=512,
        page_size=page_size,
        cache_format="mxfp4",
        mode="decode",
    )
    args = dict(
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
    inv = api.invocation_from_tensors(caps, request_ids=request_ids, **args)
    retained = []

    def prepare(state):
        (spec,) = state.layout.scratch_specs()
        scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
        scratch.fill_(0xA5)
        binding = state.bind(scratch=scratch, request_ids=request_ids, **args)
        retained.append((state, binding, scratch))
        return PreparedCall(run=lambda: state.run(binding), owners=(binding, scratch))

    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        plan = api.plan(caps, invocation=inv)
        session.prepare((plan.request(name="sm121_dense_mq", prepare_call=prepare),))
        state, binding, scratch = retained[0]
        assert state.multiquery_dense == (rows, active_sms)
        state.run(binding)
        torch.cuda.synchronize()

        ref = _reference_scores(
            q_mxfp4,
            q_scales,
            query_weights,
            pool,
            page_table,
            cache_lengths,
            int(active_width.item()),
            page_size,
            width=width,
            row_to_req=request_ids,
        )
        _assert_topk512_exact(out_i, out_v, ref)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            state.run(binding)
        out_i.fill_(-7)
        out_v.fill_(float("nan"))
        scratch.fill_(0xA5)
        g.replay()
        torch.cuda.synchronize()
        _assert_topk512_exact(out_i, out_v, ref)
