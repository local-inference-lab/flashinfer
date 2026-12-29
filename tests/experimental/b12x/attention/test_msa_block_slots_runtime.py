"""CPU contract, zero-extra-compile, and CUDA parity tests for runtime MSA block_slots."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from b12x.attention.dsa_indexer import MSACaps, plan_msa, run_msa
from b12x.attention.dsa_indexer.msa import (
    CONTRACT,
    Config,
    Query,
    _effective_block_slots,
)
from b12x.preparation import (
    DeviceIdentity,
    FrozenMapping,
    PreparationSession,
    PreparedCall,
)
from b12x.preparation.tuning import ParameterBinding

SM121_48 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
SM120_188 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000")


def _make_query(
    *, rows=16, batch=1, heads=4, pages=256, page_size=128, effort="default"
):
    return Query(
        rows=rows,
        batch=batch,
        heads=heads,
        pages=pages,
        page_size=page_size,
        cache_stride=(page_size * 128, 128, 1),
        query_stride=(heads * 128, 128, 1),
        position_dtype="int32",
        cu_dtype="int32",
        length_dtype="int32",
        table_dtype="int32",
        max_q_per_request=rows,
        autotune_effort=effort,
    )


def test_msa_block_slots_runtime_knob_and_backward_compatibility() -> None:
    knobs = {k.name: k for k in CONTRACT.knobs}
    assert knobs["warps"].binding is ParameterBinding.COMPILE
    assert knobs["block_slots"].binding is ParameterBinding.RUNTIME

    legacy = Config.from_config(FrozenMapping({"warps": 4}))
    assert legacy == Config(warps=4, block_slots=None)
    explicit = Config(warps=8, block_slots=12)
    assert (
        Config.from_config(FrozenMapping(CONTRACT.encode_config(explicit))) == explicit
    )


@pytest.mark.parametrize("device", (SM121_48, SM120_188))
@pytest.mark.parametrize(
    "rows,batch,heads,pages", ((1, 1, 2, 256), (16, 2, 4, 256), (32, 1, 4, 512))
)
def test_msa_block_slots_effort_and_zero_extra_compiles(
    device: DeviceIdentity, rows: int, batch: int, heads: int, pages: int
) -> None:
    q_off = _make_query(rows=rows, batch=batch, heads=heads, pages=pages, effort="off")
    default_cfg = CONTRACT.default_config(q_off, device)
    assert default_cfg == Config(warps=4, block_slots=None)
    assert [c for _, c in CONTRACT.eligible_plan(q_off, device).candidates] == [
        default_cfg
    ]

    q_def = replace(q_off, autotune_effort="default")
    cfgs = [c for _, c in CONTRACT.eligible_plan(q_def, device).candidates]
    assert default_cfg in cfgs
    assert len(cfgs) >= 4
    slots = {_effective_block_slots(q_def, c) for c in cfgs}
    assert q_def.block_slots in slots
    assert 1 in slots
    for c in cfgs:
        CONTRACT.validate_config(q_def, c, device)

    # Deviceless preserves singleton block_slots=None.
    deviceless = [c for _, c in CONTRACT.eligible_plan(q_def, None).candidates]
    assert {c.block_slots for c in deviceless} == {None}


def test_msa_block_slots_compile_jobs_deduplicate() -> None:
    caps = MSACaps(
        device="cpu",
        max_q_rows=16,
        max_batch=1,
        max_page_table_width=128,
        num_index_heads=2,
        page_size=128,
    )
    query = torch.empty((16, 2, 128), dtype=torch.float8_e4m3fn)
    cache = torch.empty((128, 128, 128), dtype=torch.float8_e4m3fn)
    page_table = torch.empty((1, 128), dtype=torch.int32)
    cache_lengths = torch.empty((1,), dtype=torch.int32)
    cu_seqlens_q = torch.empty((2,), dtype=torch.int32)
    positions = torch.empty((16,), dtype=torch.int32)
    plan = plan_msa(
        caps,
        query=query,
        cache=cache,
        page_table=page_table,
        cache_lengths=cache_lengths,
        cu_seqlens_q=cu_seqlens_q,
        positions=positions,
    )
    detected = SimpleNamespace(ordinal=0, identity=SM121_48)
    jobs_w4 = {
        plan._compile_jobs(Config(warps=4, block_slots=s), detected)
        for s in (None, 1, 6, 12, 24, 48)
    }
    assert len(jobs_w4) == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("block_slots", (1, 3, 6, 12, 24, 48))
def test_msa_block_slots_cuda_exact_parity(block_slots: int) -> None:
    device = torch.device("cuda", 0)
    torch.manual_seed(77)
    rows, batch, heads, pages, page_size = 16, 1, 2, 128, 128
    query = torch.randn((rows, heads, 128), device=device).to(torch.float8_e4m3fn)
    cache = torch.randn((pages, page_size, 128), device=device).to(torch.float8_e4m3fn)
    page_table = torch.arange(pages, device=device, dtype=torch.int32).unsqueeze(0)
    cache_lengths = torch.tensor([pages * page_size], device=device, dtype=torch.int32)
    cu_seqlens_q = torch.tensor([0, rows], device=device, dtype=torch.int32)
    positions = torch.arange(
        pages * page_size - rows, pages * page_size, device=device, dtype=torch.int32
    )
    out_ref = torch.empty((heads, rows, 16), device=device, dtype=torch.int32)
    out_test = torch.empty((heads, rows, 16), device=device, dtype=torch.int32)

    caps = MSACaps(
        device=device,
        max_q_rows=rows,
        max_batch=batch,
        max_page_table_width=pages,
        num_index_heads=heads,
        page_size=page_size,
    )
    p_ref = plan_msa(
        caps,
        query=query,
        cache=cache,
        page_table=page_table,
        cache_lengths=cache_lengths,
        cu_seqlens_q=cu_seqlens_q,
        positions=positions,
    )
    p_test = replace(
        plan_msa(
            caps,
            query=query,
            cache=cache,
            page_table=page_table,
            cache_lengths=cache_lengths,
            cu_seqlens_q=cu_seqlens_q,
            positions=positions,
        ),
        override=Config(warps=4, block_slots=block_slots),
    )
    scratch_ref = None
    scratch_test = None
    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:

        def _prep_ref(state):
            nonlocal scratch_ref
            (spec,) = p_ref.scratch_specs()
            scratch_ref = torch.empty(spec.shape, dtype=spec.dtype, device=device)
            return PreparedCall(
                run=lambda: state.run(
                    query,
                    cache,
                    page_table,
                    cache_lengths,
                    cu_seqlens_q,
                    positions,
                    out_ref,
                    scratch_ref,
                ),
                owners=(scratch_ref,),
            )

        def _prep_test(state):
            nonlocal scratch_test
            (spec,) = p_test.scratch_specs()
            scratch_test = torch.empty(spec.shape, dtype=spec.dtype, device=device)
            return PreparedCall(
                run=lambda: state.run(
                    query,
                    cache,
                    page_table,
                    cache_lengths,
                    cu_seqlens_q,
                    positions,
                    out_test,
                    scratch_test,
                ),
                owners=(scratch_test,),
            )

        session.prepare(
            (
                p_ref.request(name="msa_ref", prepare_call=_prep_ref),
                p_test.request(name="msa_test", prepare_call=_prep_test),
            )
        )
        out_ref.fill_(-2)
        out_test.fill_(-2)
        run_msa(
            p_ref,
            query=query,
            cache=cache,
            page_table=page_table,
            cache_lengths=cache_lengths,
            cu_seqlens_q=cu_seqlens_q,
            positions=positions,
            output=out_ref,
            scratch=scratch_ref,
        )
        run_msa(
            p_test,
            query=query,
            cache=cache,
            page_table=page_table,
            cache_lengths=cache_lengths,
            cu_seqlens_q=cu_seqlens_q,
            positions=positions,
            output=out_test,
            scratch=scratch_test,
        )
        torch.cuda.synchronize(device)
    torch.testing.assert_close(out_test, out_ref, rtol=0, atol=0)
