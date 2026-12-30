"""Compile deduplication and parity tests for paged attention graph replay kernels."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
import triton

from b12x.attention.paged import graph_replay


def _constexpr_names(kernel) -> set[str]:
    return {kernel.arg_names[index] for index in kernel.constexprs}


def _do_not_specialize_names(kernel) -> set[str]:
    return {
        kernel.arg_names[item] if isinstance(item, int) else str(item)
        for item in kernel.do_not_specialize
    }


def test_graph_replay_kernels_keep_scalar_bounds_out_of_constexprs() -> None:
    expected = {
        graph_replay.stage_decode_cuda_graph_metadata_triton: (
            {"PAGE_SIZE", "HAS_SWA", "BLOCK_PAGES"},
            {
                "req_to_token_row_stride",
                "req_to_token_numel",
                "page_table_row_stride",
                "swa_page_table_row_stride",
                "req_pool_indices_stride",
                "seq_lens_stride",
                "swa_index_mapping_size",
                "batch",
                "max_pages",
            },
        ),
        graph_replay.patch_decode_cuda_graph_current_pages_triton: (
            {
                "PAGE_SIZE",
                "FILL_VALUE",
                "HAS_SWA",
                "HAS_OUT_CACHE_LOC_SWA",
                "BLOCK_PAGES",
            },
            {
                "page_table_row_stride",
                "swa_page_table_row_stride",
                "out_cache_loc_stride",
                "out_cache_loc_swa_stride",
                "swa_index_mapping_size",
                "max_pages",
            },
        ),
        graph_replay.build_decode_graph_page_table_full_triton: (
            {"PAGE_SIZE", "BLOCK_PAGES"},
            {
                "req_to_token_row_stride",
                "req_to_token_numel",
                "page_table_row_stride",
                "max_pages",
            },
        ),
        graph_replay.update_decode_graph_metadata_fused_triton: (
            {
                "PAGE_SIZE",
                "WINDOW_PAGE_SPAN",
                "WINDOW_LEFT",
                "BLOCK_BATCH",
                "BLOCK_WORK_ITEMS",
            },
            {
                "max_chunks_per_req",
                "block_valid_capacity",
                "lut_size",
                "batch",
            },
        ),
        graph_replay.build_msa_prefill_union_metadata_triton: (
            {
                "NUM_KV_HEADS",
                "BLOCK_TOKENS",
                "TOPK",
                "TOKENS_PER_TILE",
                "MAX_UNION_BLOCKS",
            },
            {"total_q_capacity", "block_valid_capacity"},
        ),
        graph_replay.update_decode_graph_compact_work_metadata_triton: (
            {"BLOCK_CHUNKS"},
            {
                "work_items_capacity",
                "block_valid_capacity",
                "batch",
                "max_q_tiles_per_req",
            },
        ),
        graph_replay.update_msa_decode_graph_metadata_fused_triton: (
            {
                "PAGE_SIZE",
                "PAGES_PER_BLOCK",
                "BLOCK_BATCH",
                "BLOCK_WORK_ITEMS",
            },
            {"kv_chunk_size", "block_valid_capacity", "batch"},
        ),
        graph_replay.update_regular_decode_graph_metadata_fused_triton: (
            {
                "PAGE_SIZE",
                "WINDOW_PAGE_SPAN",
                "WINDOW_LEFT",
                "BLOCK_BATCH",
                "USE_LUT",
                "HAS_KV_CHUNK_SIZE_TENSOR",
            },
            {"lut_size", "batch", "fixed_kv_chunk_size"},
        ),
        graph_replay.update_decode_graph_window_start_tokens_triton: (
            {"PAGE_SIZE", "WINDOW_LEFT", "BLOCK_BATCH"},
            {"batch"},
        ),
        graph_replay.update_prefill_graph_work_metadata_triton: (
            {
                "CTA_TILE_Q",
                "GQA_GROUP_SIZE",
                "PAGE_SIZE",
                "WINDOW_LEFT",
                "SPLIT_KV",
                "ADAPTIVE_CHUNKING",
                "MSA_BLOCK_SPARSE",
                "HAS_FIXED_KV_CHUNK_SIZE",
                "BLOCK_BATCH",
                "BLOCK_WORK_ITEMS",
            },
            {
                "work_items_capacity",
                "block_valid_capacity",
                "batch",
                "max_q_tiles_per_req",
                "max_chunks_per_q_tile",
                "fixed_kv_chunk_size",
            },
        ),
        graph_replay.prefix_prefill_graph_o_indptr_triton: (
            {"BLOCK_BATCH"},
            {"batch"},
        ),
        graph_replay.update_prefill_graph_row_indptr_triton: (
            {"BLOCK_ROWS"},
            set(),
        ),
    }

    for kernel, (want_constexprs, want_dns) in expected.items():
        assert _constexpr_names(kernel) == want_constexprs, kernel.__name__
        assert _do_not_specialize_names(kernel) == want_dns, kernel.__name__

    # Compact prefill kernels intentionally keep BATCH constexpr for tl.static_range.
    assert "BATCH" in _constexpr_names(
        graph_replay.update_prefill_graph_compact_nonsplit_work_metadata_triton
    )
    assert "BATCH" in _constexpr_names(
        graph_replay.update_prefill_graph_compact_split_work_metadata_triton
    )


def test_graph_replay_launch_constexprs_deduplicate_across_buckets(
    monkeypatch,
) -> None:
    recorded: list[tuple[object, tuple[object, ...], dict[str, object]]] = []

    def fake_launch(kernel, grid, *args, **constexprs):
        runtime_params = [
            name
            for idx, name in enumerate(kernel.arg_names)
            if idx not in kernel.constexprs
        ]
        constexpr_params = _constexpr_names(kernel)
        assert len(args) == len(runtime_params), (
            f"{kernel.__name__}: got {len(args)} runtime args, "
            f"expected {len(runtime_params)} ({runtime_params})"
        )
        assert set(constexprs) == constexpr_params, (
            f"{kernel.__name__}: got constexprs {set(constexprs)}, "
            f"expected {constexpr_params}"
        )
        recorded.append((kernel, args, dict(constexprs)))
        return (kernel.__name__, tuple(sorted(constexprs.items())))

    monkeypatch.setattr(graph_replay, "launch_triton", fake_launch)

    decode_fused_keys = set()
    decode_compact_keys = set()
    msa_fused_keys = set()
    regular_fused_keys = set()
    window_keys = set()
    prefill_work_keys = set()
    prefill_prefix_keys = set()
    prefill_rows_keys = set()

    for batch, max_q_tiles, max_chunks, max_rows, chunk_size in (
        (1, 1, 2, 16, 128),
        (3, 2, 4, 64, 256),
        (7, 1, 8, 128, 512),
        (16, 2, 4, 256, 256),
        (32, 1, 6, 512, 1024),
    ):
        work_cap = batch * max_q_tiles * max_chunks
        cache_seqlens = torch.ones((batch,), dtype=torch.int32)
        cu_seqlens_q = torch.arange(batch + 1, dtype=torch.int32)
        req_idx = torch.zeros((work_cap,), dtype=torch.int32)
        qo_idx = torch.zeros((work_cap,), dtype=torch.int32)
        kv_idx = torch.zeros((work_cap,), dtype=torch.int32)
        merge_indptr = torch.zeros((batch * max_rows + 1,), dtype=torch.int32)
        o_indptr = torch.zeros((batch + 1,), dtype=torch.int32)
        valid_mask = torch.zeros((work_cap,), dtype=torch.int32)
        kv_chunk_ptr = torch.zeros((1,), dtype=torch.int32)
        win_start = torch.zeros((batch,), dtype=torch.int32)
        total_rows = torch.zeros((1,), dtype=torch.int32)
        lut = torch.ones((16,), dtype=torch.int32)

        recorded.clear()
        graph_replay.update_decode_graph_chunk_metadata_fused(
            cache_seqlens=cache_seqlens,
            request_indices=req_idx,
            qo_tile_indices=qo_idx,
            kv_tile_indices=kv_idx,
            merge_indptr=merge_indptr,
            o_indptr=o_indptr,
            block_valid_mask=valid_mask,
            kv_chunk_size_ptr=kv_chunk_ptr,
            kv_window_start_tokens=win_start,
            decode_chunk_pages_lut=lut,
            page_size=64,
            window_left=-1,
            max_q_tiles_per_req=max_q_tiles,
        )
        assert len(recorded) == 2
        decode_fused_keys.add(tuple(sorted(recorded[0][2].items())))
        decode_compact_keys.add(tuple(sorted(recorded[1][2].items())))

        recorded.clear()
        msa_cap = batch * 32
        graph_replay.update_msa_decode_graph_chunk_metadata(
            cache_seqlens=cache_seqlens,
            request_indices=torch.zeros((msa_cap,), dtype=torch.int32),
            qo_tile_indices=torch.zeros((msa_cap,), dtype=torch.int32),
            kv_tile_indices=torch.zeros((msa_cap,), dtype=torch.int32),
            merge_indptr=o_indptr,
            o_indptr=o_indptr,
            block_valid_mask=torch.zeros((msa_cap,), dtype=torch.int32),
            kv_chunk_size_ptr=kv_chunk_ptr,
            kv_window_start_tokens=win_start,
            kv_chunk_size=chunk_size,
            page_size=64,
        )
        assert len(recorded) == 2
        msa_fused_keys.add(tuple(sorted(recorded[0][2].items())))
        decode_compact_keys.add(tuple(sorted(recorded[1][2].items())))

        recorded.clear()
        graph_replay.update_regular_decode_graph_chunk_metadata_from_lut(
            cache_seqlens=cache_seqlens,
            merge_indptr=o_indptr,
            o_indptr=o_indptr,
            kv_chunk_size_ptr=kv_chunk_ptr,
            kv_window_start_tokens=win_start,
            decode_chunk_pages_lut=lut,
            page_size=64,
            window_left=-1,
        )
        assert len(recorded) == 1
        regular_fused_keys.add(tuple(sorted(recorded[0][2].items())))

        recorded.clear()
        graph_replay.update_decode_graph_window_start_tokens(
            cache_seqlens=cache_seqlens,
            kv_window_start_tokens=win_start,
            page_size=64,
            window_left=256,
        )
        assert len(recorded) == 1
        window_keys.add(tuple(sorted(recorded[0][2].items())))

        recorded.clear()
        graph_replay.update_prefill_graph_chunk_metadata(
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
            request_indices=req_idx,
            qo_tile_indices=qo_idx,
            kv_tile_indices=kv_idx,
            merge_indptr=merge_indptr,
            o_indptr=o_indptr,
            block_valid_mask=valid_mask,
            kv_chunk_size_ptr=kv_chunk_ptr,
            kv_window_start_tokens=win_start,
            total_num_rows_ptr=total_rows,
            batch=batch,
            max_q_tiles_per_req=max_q_tiles,
            max_chunks_per_q_tile=max_chunks,
            max_q_rows_per_req=max_rows,
            cta_tile_q=64,
            gqa_group_size=4,
            page_size=64,
            split_kv=True,
            window_left=-1,
            adaptive_chunking=False,
            fixed_kv_chunk_size=chunk_size,
        )
        assert len(recorded) == 3
        prefill_work_keys.add(tuple(sorted(recorded[0][2].items())))
        prefill_prefix_keys.add(tuple(sorted(recorded[1][2].items())))
        prefill_rows_keys.add(tuple(sorted(recorded[2][2].items())))

    assert len(decode_fused_keys) == 1
    assert len(decode_compact_keys) == 1
    assert len(msa_fused_keys) == 1
    assert len(regular_fused_keys) == 1
    assert len(window_keys) == 1
    assert len(prefill_work_keys) == 1
    assert len(prefill_prefix_keys) == 1
    assert len(prefill_rows_keys) == 1


def test_compile_graph_replay_matches_runtime_arg_arity(monkeypatch) -> None:
    warmed: dict[str, tuple[object, int, set[str]]] = {}

    def fake_launch(kernel, grid, *args, **constexprs):
        runtime_params = [
            name
            for idx, name in enumerate(kernel.arg_names)
            if idx not in kernel.constexprs
        ]
        assert len(args) == len(runtime_params), kernel.__name__
        assert set(constexprs) == _constexpr_names(kernel), kernel.__name__
        warmed[kernel.__name__] = (kernel, len(args), set(constexprs))
        return kernel

    monkeypatch.setattr(graph_replay, "launch_triton", fake_launch)

    batch = 5
    work_cap = batch * 2 * 4
    scratch = SimpleNamespace(
        mode="verify",
        use_cuda_graph=True,
        page_size=64,
        cache_seqlens=torch.ones((batch,), dtype=torch.int32),
        cu_seqlens_q=torch.arange(batch + 1, dtype=torch.int32),
        request_indices=torch.zeros((work_cap,), dtype=torch.int32),
        qo_tile_indices=torch.zeros((work_cap,), dtype=torch.int32),
        kv_tile_indices=torch.zeros((work_cap,), dtype=torch.int32),
        merge_indptr=torch.zeros((batch * 8 + 1,), dtype=torch.int32),
        o_indptr=torch.zeros((batch + 1,), dtype=torch.int32),
        block_valid_mask=torch.zeros((work_cap,), dtype=torch.int32),
        kv_chunk_size_ptr=torch.zeros((1,), dtype=torch.int32),
        kv_window_start_tokens=torch.zeros((batch,), dtype=torch.int32),
        total_num_rows_ptr=torch.zeros((1,), dtype=torch.int32),
        _prefill_graph_max_q_tiles_per_req=2,
        _prefill_graph_max_chunks_per_q_tile=4,
        _prefill_graph_max_q_rows_per_req=8,
        _cache_prefill_graph_replay_shape_from_plan=lambda: None,
        plan=SimpleNamespace(
            page_table_shape=(batch, 16),
            split_kv=True,
            window_left=-1,
            msa_block_sparse=False,
            msa_union_tile=False,
            cta_tile_q=64,
            gqa_group_size=4,
            kv_chunk_size=256,
        ),
    )
    programs = graph_replay.compile_graph_replay(SimpleNamespace(scratch=scratch))
    assert set(programs) == {"prefill_work", "prefill_prefix", "prefill_rows"}
    assert warmed["update_prefill_graph_work_metadata_triton"][1] == 15
    assert warmed["prefix_prefill_graph_o_indptr_triton"][1] == 2
    assert warmed["update_prefill_graph_row_indptr_triton"][1] == 3


def _clear_triton_device_caches(kernels) -> None:
    for kernel in kernels:
        kernel.device_caches.clear()


def _triton_cache_count(kernel) -> int:
    total = 0
    for entry in kernel.device_caches.values():
        kernel_cache = entry[0]
        total += len(kernel_cache)
    return total


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_graph_replay_triton_cubin_dedup_and_parity_cuda(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "triton_cache"))
    device = torch.device("cuda")
    page_size = 64

    kernels = (
        graph_replay.stage_decode_cuda_graph_metadata_triton,
        graph_replay.patch_decode_cuda_graph_current_pages_triton,
        graph_replay.build_decode_graph_page_table_full_triton,
        graph_replay.update_decode_graph_metadata_fused_triton,
        graph_replay.update_decode_graph_compact_work_metadata_triton,
        graph_replay.update_msa_decode_graph_metadata_fused_triton,
        graph_replay.update_regular_decode_graph_metadata_fused_triton,
        graph_replay.update_decode_graph_window_start_tokens_triton,
        graph_replay.update_prefill_graph_work_metadata_triton,
        graph_replay.prefix_prefill_graph_o_indptr_triton,
        graph_replay.update_prefill_graph_row_indptr_triton,
    )
    _clear_triton_device_caches(kernels)

    # 1. Stage / patch / full page-table kernels across distinct (batch, max_pages).
    for batch, max_pages in ((1, 7), (3, 17), (5, 131), (16, 260)):
        pool_rows = batch + 4
        max_tokens = (max_pages + 2) * page_size
        req_to_token = (
            torch.arange(pool_rows * max_tokens, device=device, dtype=torch.int32)
            .reshape(pool_rows, max_tokens)
            .contiguous()
        )
        req_pool_indices = torch.arange(batch, device=device, dtype=torch.int32) + 1
        seq_lens = torch.tensor(
            [page_size * (i % max_pages + 1) - (i % 5) for i in range(batch)],
            device=device,
            dtype=torch.int32,
        )
        cache_seqlens = torch.full((batch + 2,), -7, device=device, dtype=torch.int32)
        cu_seqlens_q = torch.full((batch + 3,), -9, device=device, dtype=torch.int32)
        page_table = torch.full(
            (batch, max_pages), -1, device=device, dtype=torch.int32
        )

        graph_replay.stage_decode_cuda_graph_metadata(
            req_to_token=req_to_token,
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens,
            cache_seqlens=cache_seqlens[:batch],
            cu_seqlens_q=cu_seqlens_q[: batch + 1],
            page_table=page_table,
            page_size=page_size,
        )
        torch.cuda.synchronize()
        assert cache_seqlens[:batch].tolist() == seq_lens.tolist()
        assert cache_seqlens[batch:].tolist() == [-7, -7]
        assert cu_seqlens_q[: batch + 1].tolist() == list(range(batch + 1))
        assert cu_seqlens_q[batch + 1 :].tolist() == [-9, -9]
        expected_pt = (
            req_to_token[req_pool_indices.long()][
                :, 0 : max_pages * page_size : page_size
            ]
            // page_size
        )
        assert torch.equal(page_table, expected_pt)

        # Patch current page for each row; mark row 0 invalid if batch > 1.
        out_cache_loc = (
            torch.arange(batch, device=device, dtype=torch.int32) + 5
        ) * page_size
        if batch > 1:
            cache_seqlens[0] = 1
            out_cache_loc[0] = 0
        graph_replay.patch_decode_cuda_graph_current_pages(
            cache_seqlens=cache_seqlens[:batch],
            page_table=page_table,
            out_cache_loc=out_cache_loc,
            page_size=page_size,
            fill_value=1,
        )
        torch.cuda.synchronize()
        if batch > 1:
            assert torch.all(page_table[0] == 0)
        for r in range(1 if batch > 1 else 0, batch):
            lp = min(max((int(seq_lens[r]) - 1) // page_size, 0), max_pages - 1)
            assert int(page_table[r, lp]) == int(out_cache_loc[r]) // page_size

        # Full page table rebuild.
        pt2 = torch.full((batch, max_pages), -1, device=device, dtype=torch.int32)
        page_blocks = triton.cdiv(max_pages, graph_replay._DECODE_BLOCK_PAGES)
        graph_replay.build_decode_graph_page_table_full_triton[(batch, page_blocks)](
            req_to_token,
            req_pool_indices,
            pt2,
            req_to_token.stride(0),
            req_to_token.numel(),
            pt2.stride(0),
            max_pages,
            PAGE_SIZE=page_size,
            BLOCK_PAGES=graph_replay._DECODE_BLOCK_PAGES,
        )
        torch.cuda.synchronize()
        assert torch.equal(pt2, expected_pt)

    assert (
        _triton_cache_count(graph_replay.stage_decode_cuda_graph_metadata_triton) == 1
    )
    assert (
        _triton_cache_count(graph_replay.patch_decode_cuda_graph_current_pages_triton)
        == 1
    )
    assert (
        _triton_cache_count(graph_replay.build_decode_graph_page_table_full_triton) == 1
    )

    # 2. Split decode, MSA decode, regular decode, and window-start across buckets
    # including block_valid_capacity > 512 to exercise multi-iteration zeroing loop.
    lut_host = [1, 1, 2, 2, 2, 2, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4]
    lut = graph_replay.make_decode_chunk_pages_lut_tensor(lut_host, device=device)
    for batch, max_q_tiles, max_chunks, fixed_chunk in (
        (1, 1, 4, 128),
        (3, 2, 8, 256),
        (7, 1, 16, 128),
        (16, 2, 24, 512),
        (32, 1, 40, 256),
    ):
        work_cap = batch * max_q_tiles * max_chunks
        cache_seqlens = torch.tensor(
            [page_size * ((i % 12) + 1) + 7 for i in range(batch)],
            device=device,
            dtype=torch.int32,
        )
        req_idx = torch.full((work_cap,), -1, device=device, dtype=torch.int32)
        qo_idx = torch.full((work_cap,), -1, device=device, dtype=torch.int32)
        kv_idx = torch.full((work_cap,), -1, device=device, dtype=torch.int32)
        merge_indptr = torch.full((batch + 1,), -1, device=device, dtype=torch.int32)
        o_indptr = torch.full((batch + 1,), -1, device=device, dtype=torch.int32)
        valid_mask = torch.full((work_cap,), 99, device=device, dtype=torch.int32)
        kv_chunk_ptr = torch.zeros((1,), device=device, dtype=torch.int32)
        win_start = torch.full((batch,), -1, device=device, dtype=torch.int32)

        graph_replay.update_decode_graph_chunk_metadata_fused(
            cache_seqlens=cache_seqlens,
            request_indices=req_idx,
            qo_tile_indices=qo_idx,
            kv_tile_indices=kv_idx,
            merge_indptr=merge_indptr,
            o_indptr=o_indptr,
            block_valid_mask=valid_mask,
            kv_chunk_size_ptr=kv_chunk_ptr,
            kv_window_start_tokens=win_start,
            decode_chunk_pages_lut=lut,
            page_size=page_size,
            window_left=-1,
            max_q_tiles_per_req=max_q_tiles,
        )
        torch.cuda.synchronize()
        pages_list = [
            max(math.ceil(int(c) / page_size), 1) for c in cache_seqlens.tolist()
        ]
        policy_pages = min(max(max(pages_list), 1), len(lut_host))
        chunk_pages = max(
            lut_host[policy_pages - 1],
            max(math.ceil(p / max_chunks) for p in pages_list),
        )
        chunks_list = [max(math.ceil(p / chunk_pages), 1) for p in pages_list]
        expected_indptr = [0]
        for c in chunks_list:
            expected_indptr.append(expected_indptr[-1] + c)
        assert int(kv_chunk_ptr.item()) == chunk_pages * page_size
        assert merge_indptr.tolist() == expected_indptr
        assert o_indptr.tolist() == expected_indptr
        total_active = expected_indptr[-1] * max_q_tiles
        assert valid_mask[:total_active].tolist() == [1] * total_active
        assert valid_mask[total_active:].tolist() == [0] * (work_cap - total_active)

        # MSA decode fused + compact.
        msa_cap = batch * 32
        msa_valid = torch.full((msa_cap,), 77, device=device, dtype=torch.int32)
        msa_o = torch.full((batch + 1,), -1, device=device, dtype=torch.int32)
        msa_m = torch.full((batch + 1,), -1, device=device, dtype=torch.int32)
        graph_replay.update_msa_decode_graph_chunk_metadata(
            cache_seqlens=cache_seqlens,
            request_indices=torch.zeros((msa_cap,), device=device, dtype=torch.int32),
            qo_tile_indices=torch.zeros((msa_cap,), device=device, dtype=torch.int32),
            kv_tile_indices=torch.zeros((msa_cap,), device=device, dtype=torch.int32),
            merge_indptr=msa_m,
            o_indptr=msa_o,
            block_valid_mask=msa_valid,
            kv_chunk_size_ptr=kv_chunk_ptr,
            kv_window_start_tokens=win_start,
            kv_chunk_size=fixed_chunk,
            page_size=page_size,
        )
        torch.cuda.synchronize()
        assert int(kv_chunk_ptr.item()) == fixed_chunk
        assert int(msa_valid.sum().item()) == int(msa_o[-1].item())

        # Regular decode (fixed chunk size, non-LUT).
        reg_o = torch.full((batch + 1,), -1, device=device, dtype=torch.int32)
        reg_m = torch.full((batch + 1,), -1, device=device, dtype=torch.int32)
        graph_replay.update_regular_decode_graph_chunk_metadata(
            cache_seqlens=cache_seqlens,
            merge_indptr=reg_m,
            o_indptr=reg_o,
            kv_chunk_size_ptr=kv_chunk_ptr,
            kv_chunk_size=fixed_chunk,
            kv_window_start_tokens=win_start,
            max_chunks_per_req=1,
            page_size=page_size,
            window_left=-1,
        )
        torch.cuda.synchronize()
        assert int(kv_chunk_ptr.item()) == fixed_chunk
        reg_expected = [0]
        for p in pages_list:
            reg_expected.append(
                reg_expected[-1] + max(math.ceil((p * page_size) / fixed_chunk), 1)
            )
        assert reg_o.tolist() == reg_expected

        # Window start tokens.
        graph_replay.update_decode_graph_window_start_tokens(
            cache_seqlens=cache_seqlens,
            kv_window_start_tokens=win_start,
            page_size=page_size,
            window_left=256,
        )
        torch.cuda.synchronize()
        assert win_start.tolist() == [
            (max(int(c) - 1 - 256, 0) // page_size) * page_size
            for c in cache_seqlens.tolist()
        ]

    assert (
        _triton_cache_count(graph_replay.update_decode_graph_metadata_fused_triton) == 1
    )
    assert (
        _triton_cache_count(
            graph_replay.update_decode_graph_compact_work_metadata_triton
        )
        == 1
    )
    assert (
        _triton_cache_count(graph_replay.update_msa_decode_graph_metadata_fused_triton)
        == 1
    )
    assert (
        _triton_cache_count(
            graph_replay.update_regular_decode_graph_metadata_fused_triton
        )
        == 1
    )
    assert (
        _triton_cache_count(graph_replay.update_decode_graph_window_start_tokens_triton)
        == 1
    )

    # 3. Split prefill work + prefix + row indptr across distinct (batch, tiles, chunks, rows, chunk_size).
    for batch, max_q_tiles, max_chunks, max_rows, fixed_chunk in (
        (1, 1, 2, 16, 128),
        (3, 2, 4, 32, 256),
        (7, 2, 5, 32, 512),
        (16, 1, 6, 16, 256),
    ):
        work_cap = batch * max_q_tiles * max_chunks
        q_lens = [min(max_rows, 4 + (i % 5) * 3) for i in range(batch)]
        cu_q_list = [0]
        for q in q_lens:
            cu_q_list.append(cu_q_list[-1] + q)
        cache_list = [q + page_size * ((i % 4) + 1) for i, q in enumerate(q_lens)]
        cache_seqlens = torch.tensor(cache_list, device=device, dtype=torch.int32)
        cu_seqlens_q = torch.tensor(cu_q_list, device=device, dtype=torch.int32)
        req_idx = torch.full((work_cap,), -1, device=device, dtype=torch.int32)
        qo_idx = torch.full((work_cap,), -1, device=device, dtype=torch.int32)
        kv_idx = torch.full((work_cap,), -1, device=device, dtype=torch.int32)
        merge_indptr = torch.full(
            (cu_q_list[-1] + 1,), -1, device=device, dtype=torch.int32
        )
        o_indptr = torch.full((batch + 1,), -1, device=device, dtype=torch.int32)
        valid_mask = torch.full((work_cap,), -1, device=device, dtype=torch.int32)
        kv_chunk_ptr = torch.zeros((1,), device=device, dtype=torch.int32)
        win_start = torch.full((batch,), -1, device=device, dtype=torch.int32)
        total_rows = torch.zeros((1,), device=device, dtype=torch.int32)

        graph_replay.update_prefill_graph_chunk_metadata(
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
            request_indices=req_idx,
            qo_tile_indices=qo_idx,
            kv_tile_indices=kv_idx,
            merge_indptr=merge_indptr,
            o_indptr=o_indptr,
            block_valid_mask=valid_mask,
            kv_chunk_size_ptr=kv_chunk_ptr,
            kv_window_start_tokens=win_start,
            total_num_rows_ptr=total_rows,
            batch=batch,
            max_q_tiles_per_req=max_q_tiles,
            max_chunks_per_q_tile=max_chunks,
            max_q_rows_per_req=max_rows,
            cta_tile_q=64,
            gqa_group_size=4,
            page_size=page_size,
            split_kv=True,
            window_left=-1,
            adaptive_chunking=False,
            fixed_kv_chunk_size=fixed_chunk,
        )
        torch.cuda.synchronize()
        assert int(kv_chunk_ptr.item()) == fixed_chunk
        assert int(total_rows.item()) == cu_q_list[-1]
        chunk_pages = max(math.ceil(fixed_chunk / page_size), 1)
        exp_o = [0]
        exp_merge = [0]
        for q, c in zip(q_lens, cache_list, strict=True):
            eff_pages = max(math.ceil(c / page_size), 1)
            nchunks = max(math.ceil(eff_pages / chunk_pages), 1)
            start = exp_o[-1]
            exp_o.append(start + q * nchunks)
            for r in range(1, q + 1):
                exp_merge.append(start + r * nchunks)
        assert o_indptr.tolist() == exp_o
        assert merge_indptr.tolist() == exp_merge

    assert (
        _triton_cache_count(graph_replay.update_prefill_graph_work_metadata_triton) == 1
    )
    assert _triton_cache_count(graph_replay.prefix_prefill_graph_o_indptr_triton) == 1
    assert _triton_cache_count(graph_replay.update_prefill_graph_row_indptr_triton) == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_prepared_prefill_work_cuda_graph_replay_matches_live(
    tmp_path, monkeypatch
) -> None:
    from b12x._lib.compile_plan import compile_only_launches

    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "triton_cache_cg"))
    device = torch.device("cuda")
    page_size = 64
    batch = 5
    max_q_tiles = 2
    max_chunks = 4
    max_rows = 16
    work_cap = batch * max_q_tiles * max_chunks

    cache_seqlens = torch.tensor(
        [128, 256, 384, 512, 192], device=device, dtype=torch.int32
    )
    cu_seqlens_q = torch.tensor(
        [0, 4, 12, 18, 28, 36], device=device, dtype=torch.int32
    )
    req_idx = torch.zeros((work_cap,), device=device, dtype=torch.int32)
    qo_idx = torch.zeros((work_cap,), device=device, dtype=torch.int32)
    kv_idx = torch.zeros((work_cap,), device=device, dtype=torch.int32)
    merge_indptr = torch.zeros(
        (batch * max_rows + 1,), device=device, dtype=torch.int32
    )
    o_indptr = torch.zeros((batch + 1,), device=device, dtype=torch.int32)
    valid_mask = torch.zeros((work_cap,), device=device, dtype=torch.int32)
    kv_chunk_ptr = torch.zeros((1,), device=device, dtype=torch.int32)
    win_start = torch.zeros((batch,), device=device, dtype=torch.int32)
    total_rows = torch.zeros((1,), device=device, dtype=torch.int32)

    scratch = SimpleNamespace(
        mode="verify",
        use_cuda_graph=True,
        page_size=page_size,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
        request_indices=req_idx,
        qo_tile_indices=qo_idx,
        kv_tile_indices=kv_idx,
        merge_indptr=merge_indptr,
        o_indptr=o_indptr,
        block_valid_mask=valid_mask,
        kv_chunk_size_ptr=kv_chunk_ptr,
        kv_window_start_tokens=win_start,
        total_num_rows_ptr=total_rows,
        _prefill_graph_max_q_tiles_per_req=max_q_tiles,
        _prefill_graph_max_chunks_per_q_tile=max_chunks,
        _prefill_graph_max_q_rows_per_req=max_rows,
        _cache_prefill_graph_replay_shape_from_plan=lambda: None,
        plan=SimpleNamespace(
            page_table_shape=(batch, 16),
            split_kv=True,
            window_left=-1,
            msa_block_sparse=False,
            msa_union_tile=False,
            cta_tile_q=64,
            gqa_group_size=4,
            kv_chunk_size=256,
        ),
    )
    with compile_only_launches():
        prepared = graph_replay.compile_graph_replay(SimpleNamespace(scratch=scratch))

    def run_once():
        graph_replay.update_prefill_graph_chunk_metadata(
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
            request_indices=req_idx,
            qo_tile_indices=qo_idx,
            kv_tile_indices=kv_idx,
            merge_indptr=merge_indptr,
            o_indptr=o_indptr,
            block_valid_mask=valid_mask,
            kv_chunk_size_ptr=kv_chunk_ptr,
            kv_window_start_tokens=win_start,
            total_num_rows_ptr=total_rows,
            batch=batch,
            max_q_tiles_per_req=max_q_tiles,
            max_chunks_per_q_tile=max_chunks,
            max_q_rows_per_req=max_rows,
            cta_tile_q=64,
            gqa_group_size=4,
            page_size=page_size,
            split_kv=True,
            window_left=-1,
            adaptive_chunking=True,
            fixed_kv_chunk_size=256,
            _prepared=prepared,
        )

    # Warmup, capture graph, mutate live lengths, and replay.
    run_once()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        run_once()

    new_cache = torch.tensor(
        [640, 320, 768, 128, 512], device=device, dtype=torch.int32
    )
    new_cu_q = torch.tensor([0, 6, 10, 20, 24, 30], device=device, dtype=torch.int32)
    cache_seqlens.copy_(new_cache)
    cu_seqlens_q.copy_(new_cu_q)
    g.replay()
    torch.cuda.synchronize()

    policy_pages = max(math.ceil(int(c) / page_size) for c in new_cache.tolist())
    adaptive_chunk_pages = max(math.ceil(policy_pages / max_chunks), 1)
    assert int(kv_chunk_ptr.item()) == adaptive_chunk_pages * page_size
    assert int(total_rows.item()) == 30
    exp_o = [0]
    exp_merge = [0]
    q_lens = [new_cu_q[i + 1].item() - new_cu_q[i].item() for i in range(batch)]
    for q, c in zip(q_lens, new_cache.tolist(), strict=True):
        eff_pages = max(math.ceil(c / page_size), 1)
        nchunks = max(math.ceil(eff_pages / adaptive_chunk_pages), 1)
        start = exp_o[-1]
        exp_o.append(start + q * nchunks)
        for r in range(1, q + 1):
            exp_merge.append(start + r * nchunks)
    assert o_indptr.tolist() == exp_o
    assert merge_indptr[:31].tolist() == exp_merge
