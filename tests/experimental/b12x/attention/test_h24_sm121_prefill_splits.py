"""CPU contract and GB10 CUDA parity/CUDAGraph tests for SM121 H24 MLA Split-KV."""

from __future__ import annotations

import math

import pytest
import torch

from b12x._lib.utils.device import get_active_sm_count, limit_active_sm_count
from b12x.attention import compressed_sparse_mla as csm
from b12x.attention._shared.mla.compressed_reference import (
    pack_deepseek_v41_cache_reference,
)
from b12x.attention._shared.mla.traits import (
    resolve_h24_adaptive_s1_min_live,
    resolve_h24_prefill_splits,
)
from b12x.attention.compressed_sparse_mla._scratch import (
    plan_compressed_sparse_mla_scratch,
)
from b12x.attention.compressed_sparse_mla._tuning import SparseMlaConfig
from b12x.preparation import PreparationSession, PreparedCall

from ..conftest import require_b12x

_SM_SCALE = 1.0 / math.sqrt(512.0)


@pytest.mark.parametrize(
    ("rows", "n_tiles", "expected"),
    [
        # Dual-cache 40 tiles (SWA=512 + IDX=2048) on 48-SM GB10:
        (1, 40, 10),
        (2, 40, 10),
        (4, 40, 10),
        (8, 40, 6),
        (16, 40, 3),
        (24, 40, 2),
        (32, 40, 3),
        (48, 40, 1),
        (64, 40, 3),
        (96, 40, 2),
        (128, 40, 3),
        (129, 40, 1),
        # Dual-cache 34 tiles (SWA=128 + IDX=2048) on 48-SM GB10:
        (8, 34, 6),
        (16, 34, 3),
        (24, 34, 2),
        (32, 34, 3),
        (48, 34, 1),
        (64, 34, 3),
        (96, 34, 2),
        (128, 34, 3),
        # SWA-only 8 tiles (SWA=512) on 48-SM GB10:
        (1, 8, 8),
        (2, 8, 8),
        (4, 8, 4),
        (8, 8, 4),
        (16, 8, 3),
        (24, 8, 2),
        (32, 8, 1),
        (48, 8, 1),
        (64, 8, 1),
        (96, 8, 1),
        (128, 8, 1),
    ],
)
def test_sm121_48sm_h24_prefill_split_schedule(
    rows: int, n_tiles: int, expected: int
) -> None:
    """SM121 48-SM H24 split schedule matches wave-balanced cold-L2 optima."""
    got = resolve_h24_prefill_splits(
        rows, n_tiles, compute_capability=(12, 1), sm_count=48
    )
    assert got == expected


def test_non_sm121_and_explicit_overrides_invariant() -> None:
    """SM120, SM103, deviceless, >64-SM SM121, and explicit num_splits stay unchanged."""
    for cap, sms in [
        (None, None),
        ((12, 0), 170),
        ((12, 0), 188),
        ((10, 3), 148),
        ((12, 1), None),
        ((12, 1), 0),
        ((12, 1), True),
        ((12, 1), 96),
    ]:
        for rows in (1, 8, 16, 32, 48, 64, 96, 128):
            assert (
                resolve_h24_prefill_splits(
                    rows, 40, compute_capability=cap, sm_count=sms
                )
                == 4
            )
            assert (
                resolve_h24_prefill_splits(
                    rows, 8, compute_capability=cap, sm_count=sms
                )
                == 4
            )
        assert (
            resolve_h24_prefill_splits(129, 40, compute_capability=cap, sm_count=sms)
            == 1
        )
        assert (
            resolve_h24_adaptive_s1_min_live(96, compute_capability=cap, sm_count=sms)
            == 96
        )

    # SM121 adaptive_s1_min_live caps at 2x active SM count (avoids overriding
    # planned S=3 at dense R=64 while keeping R>=96 / 80 on use_s1_fast).
    assert (
        resolve_h24_adaptive_s1_min_live(96, compute_capability=(12, 1), sm_count=48)
        == 96
    )
    assert (
        resolve_h24_adaptive_s1_min_live(96, compute_capability=(12, 1), sm_count=40)
        == 80
    )

    # Explicit num_splits always honored on SM121.
    for explicit in (1, 2, 4, 6, 8):
        assert (
            resolve_h24_prefill_splits(
                48, 40, num_splits=explicit, compute_capability=(12, 1), sm_count=48
            )
            == explicit
        )


def test_offline_cpu_scratch_plan_and_split_buffer_validation() -> None:
    """Offline scratch planning honors explicit (compute_capability, sm_count) without CUDA,
    and split-KV buffer validation rejects mismatched split counts/dtypes/devices."""
    from b12x.attention._shared.mla.h24_prefill import _validate_h24_split_buffers

    caps = csm.Caps(
        device="cpu",
        num_q_heads=24,
        max_q_rows=4,
        max_width=2560,
        max_page_table_width=32,
        dtype=torch.bfloat16,
        kv_dtype=torch.uint8,
        head_dim=512,
        v_head_dim=512,
        max_batch=1,
        max_kv_rows=2048,
        page_size=64,
        layout="compressed_dsv4",
        cache_format="deepseek_v41",
        mode="verify",
        swa_width=512,
        indexed_width=2048,
        swa_page_size=64,
        indexed_page_size=64,
        use_cuda_graph=True,
        output_mode="provided",
    )
    cfg = SparseMlaConfig(
        max_chunks_per_row=1,
        split_chunk_size=128,
        single_pass=True,
        v41_compute_mode="bf16",
    )
    plan_sm121 = plan_compressed_sparse_mla_scratch(
        caps,
        execution_config=cfg,
        compute_capability=(12, 1),
        sm_count=48,
    )
    plan_sm120 = plan_compressed_sparse_mla_scratch(
        caps,
        execution_config=cfg,
        compute_capability=(12, 0),
        sm_count=170,
    )
    assert plan_sm121.layout.h24_prefill_splits == 10
    assert plan_sm120.layout.h24_prefill_splits == 4
    assert plan_sm121.layout.nbytes > plan_sm120.layout.nbytes

    # Validator accepts exact S=10 buffers and rejects legacy S=4, wrong dtype, and short rows.
    ok_out = torch.empty((4, 24, 10, 512), dtype=torch.bfloat16)
    ok_lse = torch.empty((4, 24, 10), dtype=torch.float32)
    _validate_h24_split_buffers(
        ok_out,
        ok_lse,
        rows=4,
        num_splits=10,
        device=torch.device("cpu"),
        context="H24 split-KV",
    )
    bad_out_splits = torch.empty((4, 24, 4, 512), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="mid_out must be bfloat16"):
        _validate_h24_split_buffers(
            bad_out_splits,
            ok_lse,
            rows=4,
            num_splits=10,
            device=torch.device("cpu"),
            context="H24 split-KV",
        )
    bad_lse_splits = torch.empty((4, 24, 4), dtype=torch.float32)
    with pytest.raises(ValueError, match="mid_lse must be float32"):
        _validate_h24_split_buffers(
            ok_out,
            bad_lse_splits,
            rows=4,
            num_splits=10,
            device=torch.device("cpu"),
            context="H24 split-KV",
        )
    bad_out_dtype = torch.empty((4, 24, 10, 512), dtype=torch.float32)
    with pytest.raises(ValueError, match="mid_out must be bfloat16"):
        _validate_h24_split_buffers(
            bad_out_dtype,
            ok_lse,
            rows=4,
            num_splits=10,
            device=torch.device("cpu"),
            context="H24 split-KV",
        )
    with pytest.raises(ValueError, match="mid_out must be bfloat16"):
        _validate_h24_split_buffers(
            ok_out,
            ok_lse,
            rows=8,
            num_splits=10,
            device=torch.device("cpu"),
            context="H24 split-KV",
        )


@pytest.mark.parametrize("active_sms", (None, 40))
@pytest.mark.parametrize(
    ("rows", "swa_w", "idx_w"),
    [
        (8, 512, 2048),  # S=6 on 48 SMs (dual-cache MTP-7 verify)
        (16, 512, 2048),  # S=3 on 48 SMs
        (48, 512, 2048),  # S=1 on 48 SMs (exact 1 wave)
        (64, 512, 0),  # S=1 on 48 SMs (SWA-only)
        (16, 512, 0),  # S=3 on 48 SMs (SWA-only)
    ],
)
@torch.inference_mode()
def test_sm121_prepared_h24_prefill_parity_scratch_and_cudagraph(
    active_sms: int | None, rows: int, swa_w: int, idx_w: int
) -> None:
    """Prepared compressed_sparse_mla H24 prefill matches S=1 reference and replays in CUDAGraph."""
    device = require_b12x()
    if torch.cuda.get_device_capability(device) != (12, 1):
        pytest.skip("SM121-specific H24 prefill split test")
    from b12x.attention._shared.mla.h24_prefill import run_h24_prefill

    page_size = 64
    gen = torch.Generator(device=device).manual_seed(12140 + rows * 17 + idx_w)
    swa_kv = (torch.randn((swa_w, 512), device=device, generator=gen) * 0.25).bfloat16()
    swa_cache = pack_deepseek_v41_cache_reference(
        swa_kv, page_size=page_size, cache_kind="swa"
    )
    idx_cache = None
    idx_indices = None
    idx_lengths = None
    if idx_w > 0:
        idx_kv = (
            torch.randn((idx_w, 512), device=device, generator=gen) * 0.25
        ).bfloat16()
        idx_cache = pack_deepseek_v41_cache_reference(
            idx_kv, page_size=page_size, cache_kind="indexed"
        )
        idx_indices = (
            torch.arange(idx_w, device=device, dtype=torch.int32)
            .unsqueeze(0)
            .expand(rows, -1)
            .contiguous()
        )
        idx_lengths = torch.full((rows,), idx_w, device=device, dtype=torch.int32)

    q = (torch.randn((rows, 24, 512), device=device, generator=gen) * 0.25).bfloat16()
    sink = torch.randn((24,), device=device, dtype=torch.float32, generator=gen) * 0.1
    swa_indices = (
        torch.arange(swa_w, device=device, dtype=torch.int32)
        .unsqueeze(0)
        .expand(rows, -1)
        .contiguous()
    )
    swa_lengths = torch.full((rows,), swa_w, device=device, dtype=torch.int32)
    out = torch.empty((rows, 24, 512), dtype=torch.bfloat16, device=device)

    ref_kw = dict(
        q=q,
        kv_cache=swa_cache,
        topk_indices=swa_indices,
        sm_scale=_SM_SCALE,
        page_block_size=page_size,
        topk_length=swa_lengths,
        attn_sink=sink,
        num_splits=1,
        adaptive_s1=False,
    )
    if idx_w > 0:
        ref_kw.update(
            extra_kv_cache=idx_cache,
            extra_indices=idx_indices,
            extra_topk_length=idx_lengths,
            extra_page_block_size=page_size,
        )
    ref_out, _ = run_h24_prefill(**ref_kw)
    torch.cuda.synchronize(device)

    with limit_active_sm_count(active_sms, device=device):
        eff_sms = int(get_active_sm_count(device))
        n_tiles = swa_w // 64 + (idx_w // 64 if idx_w > 0 else 0)
        expected_splits = resolve_h24_prefill_splits(
            rows, n_tiles, compute_capability=(12, 1), sm_count=eff_sms
        )
        caps = csm.Caps(
            device=device,
            num_q_heads=24,
            max_q_rows=rows,
            max_width=swa_w + idx_w,
            max_page_table_width=max(swa_w, idx_w) // page_size,
            dtype=torch.bfloat16,
            kv_dtype=torch.uint8,
            head_dim=512,
            v_head_dim=512,
            max_batch=max(1, rows // 8),
            max_kv_rows=max(swa_w, idx_w),
            page_size=page_size,
            layout="compressed_dsv4",
            cache_format="deepseek_v41",
            mode="verify",
            swa_width=swa_w,
            indexed_width=idx_w,
            swa_page_size=page_size,
            indexed_page_size=page_size,
            use_cuda_graph=True,
            output_mode="provided",
        )
        inv = csm.invocation_from_tensors(
            q=q,
            swa_k_cache=swa_cache,
            indexed_k_cache=idx_cache,
            attn_sink=sink,
            out=out,
            return_lse=False,
        )
        decl = csm.plan(caps, invocation=inv)
        retained = []

        def _prep(state):
            (spec,) = state.scratch_specs()
            sc = torch.empty(spec.shape, dtype=spec.dtype, device=device)
            b = state.bind_for_preparation(
                scratch=sc,
                q=q,
                swa_indices=swa_indices,
                swa_lengths=swa_lengths,
                indexed_indices=idx_indices,
                indexed_lengths=idx_lengths,
            )
            retained.append((state, b, sc))
            return PreparedCall(
                run=lambda: state.run(
                    b,
                    swa_k_cache=swa_cache,
                    indexed_k_cache=idx_cache,
                    sm_scale=_SM_SCALE,
                    attn_sink=sink,
                    out=out,
                ),
                owners=(b, sc),
            )

        with PreparationSession(
            device=device, autotune=False, compile_workers=1
        ) as session:
            session.prepare((decl.request(name="h24_sm121", prepare_call=_prep),))
            state, binding, _ = retained[0]
            assert state.h24_prefill_splits == expected_splits
            state.run(
                binding,
                swa_k_cache=swa_cache,
                indexed_k_cache=idx_cache,
                sm_scale=_SM_SCALE,
                attn_sink=sink,
                out=out,
            )
            torch.cuda.synchronize(device)
            eager_out = out.clone()
            assert torch.isfinite(eager_out).all()
            assert (eager_out.float() - ref_out.float()).abs().max().item() <= 2e-2

            out.zero_()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                state.run(
                    binding,
                    swa_k_cache=swa_cache,
                    indexed_k_cache=idx_cache,
                    sm_scale=_SM_SCALE,
                    attn_sink=sink,
                    out=out,
                )
            graph.replay()
            torch.cuda.synchronize(device)
            assert torch.equal(out, eager_out)
