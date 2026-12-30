"""CPU signature and SM12x CUDA cubin-dedup/parity tests for MLA final LSE and DSA schedule Triton kernels."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from b12x.attention._shared.mla import api as mla_api
from b12x.attention.dsa_indexer import schedule_metadata as sched_mod


def test_mla_final_lse_and_dsa_schedule_do_not_specialize_contracts():
    pytest.importorskip("triton")

    lse_kernel = mla_api._split_decode_final_lse_kernel
    expected_lse_runtime = {
        "tmp_lse_stride_b",
        "tmp_lse_stride_h",
        "tmp_lse_stride_c",
        "out_lse_stride_b",
        "out_lse_stride_h",
        "chunk_count",
    }
    assert expected_lse_runtime <= set(lse_kernel.do_not_specialize)
    constexpr_names = {p.name for p in lse_kernel.params if p.is_constexpr}
    assert expected_lse_runtime.isdisjoint(constexpr_names)
    assert {"block_c", "natural_scale"} <= constexpr_names

    sched_kernel = sched_mod._build_paged_mqa_schedule_triton
    expected_sched_runtime = {
        "batch_size",
        "next_n",
        "num_sms",
        "context_lens_row_stride",
        "schedule_row_stride",
        "split_kv",
    }
    assert expected_sched_runtime <= set(sched_kernel.do_not_specialize)
    sched_constexprs = {p.name for p in sched_kernel.params if p.is_constexpr}
    assert {"IS_CONTEXT_LENS_2D", "BLOCK_BATCH", "BLOCK_SMS"} <= sched_constexprs


def test_split_decode_final_lse_shared_cubin_across_chunks_and_strides():
    from b12x._lib.compiler import clear_compile_cache
    from b12x.testing.reference.helpers import require_b12x

    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(1502)

    clear_compile_cache()
    mla_api._split_decode_final_lse_kernel.device_caches.clear()
    try:
        # All (q_rows, num_heads, chunk_count) cases with chunk_count in 5..8 share block_c=8.
        cases = (
            (1, 8, 5),
            (4, 16, 6),
            (7, 16, 7),
            (16, 128, 8),
        )
        launched = []
        for q_rows, num_heads, chunk_count in cases:
            tmp_lse = torch.randn(
                q_rows, num_heads, chunk_count + 2, device=device, dtype=torch.float32
            )
            final_lse = torch.full(
                (q_rows, num_heads), float("nan"), device=device, dtype=torch.float32
            )
            ws = SimpleNamespace(tmp_lse=tmp_lse, final_lse=final_lse)
            resolved: list[object] = []
            out = mla_api._final_lse_from_split_workspace(
                workspace=ws,
                q_rows=q_rows,
                num_heads=num_heads,
                launch_num_chunks=chunk_count,
                scale="base2",
                resolved_programs=resolved,
            )
            torch.cuda.synchronize(device)
            launched.append(resolved[-1])
            ref = (
                torch.logsumexp(tmp_lse[:, :, :chunk_count] * mla_api._LN2, dim=-1)
                / mla_api._LN2
            )
            torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)

        assert len({prog.hash for prog in launched}) == 1
    finally:
        mla_api._split_decode_final_lse_kernel.device_caches.clear()
        clear_compile_cache()


def test_paged_mqa_schedule_shared_cubin_across_batch_next_n_and_num_sms():
    from b12x._lib.compiler import clear_compile_cache
    from b12x.testing.reference.helpers import require_b12x

    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(1503)

    clear_compile_cache()
    sched_mod._build_paged_mqa_schedule_triton.device_caches.clear()
    try:
        # All 2D cases with batch in 9..16 (BLOCK_BATCH=16) and num_sms in 32..48 (BLOCK_SMS=64)
        # share one Triton cubin despite varying batch_size, next_n, num_sms, and split_kv.
        cases = (
            (9, 1, 32, 64, 1),
            (12, 2, 40, 64, 2),
            (16, 4, 48, 64, 4),
            (15, 8, 44, 128, 1),
        )
        for batch, next_n, num_sms, block_kv, pages_per_split in cases:
            context_lens = torch.randint(
                0, 4096, (batch, next_n), device=device, dtype=torch.int32
            )
            out_triton = torch.full(
                (num_sms + 1, 2), -1, device=device, dtype=torch.int32
            )
            out_torch = torch.full(
                (num_sms + 1, 2), -1, device=device, dtype=torch.int32
            )
            sched_mod.build_paged_mqa_schedule_metadata_triton(
                context_lens,
                block_kv=block_kv,
                num_sms=num_sms,
                pages_per_split=pages_per_split,
                out=out_triton,
            )
            sched_mod.build_paged_mqa_schedule_metadata_torch(
                context_lens,
                block_kv=block_kv,
                num_sms=num_sms,
                pages_per_split=pages_per_split,
                out=out_torch,
            )
            torch.cuda.synchronize(device)
            assert torch.equal(out_triton, out_torch)

        # Only 1 compiled kernel in Triton cache across all 4 varying 2D shapes.
        kernel_cache = sched_mod._build_paged_mqa_schedule_triton.device_caches[
            device.index
        ][0]
        assert len(kernel_cache) == 1
    finally:
        sched_mod._build_paged_mqa_schedule_triton.device_caches.clear()
        clear_compile_cache()
