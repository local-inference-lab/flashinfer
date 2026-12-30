"""Compile-job and Triton cubin deduplication tests for the MSA block-sparse indexer."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from b12x.attention.dsa_indexer import MSACaps, plan_msa, run_msa
from b12x.attention.dsa_indexer.msa import Config, _score, _select
from b12x.preparation import DeviceIdentity, PreparationSession, PreparedCall

SM121_48 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")


def _constexpr_names(kernel) -> set[str]:
    return {kernel.arg_names[index] for index in kernel.constexprs}


def _do_not_specialize_names(kernel) -> set[str]:
    return {
        kernel.arg_names[item] if isinstance(item, int) else str(item)
        for item in kernel.do_not_specialize
    }


def test_msa_triton_kernels_keep_rows_and_batch_runtime() -> None:
    assert "ROWS" not in _constexpr_names(_score)
    assert "ROWS" in _do_not_specialize_names(_score)
    assert "BLOCK_SLOTS" in _do_not_specialize_names(_score)

    assert "ROWS" not in _constexpr_names(_select)
    assert "BATCH" not in _constexpr_names(_select)
    assert "ROWS" in _do_not_specialize_names(_select)
    assert "BATCH" in _do_not_specialize_names(_select)


def test_msa_compile_jobs_deduplicate_across_capacity_buckets() -> None:
    detected = SimpleNamespace(ordinal=0, identity=SM121_48)
    heads, pages, page_size = 2, 128, 128
    cache = torch.empty((pages, page_size, 128), dtype=torch.float8_e4m3fn)

    jobs_w4 = set()
    jobs_w8 = set()
    plans = []
    for rows, batch, max_q_per_req in (
        (1, 1, 1),
        (4, 2, 2),
        (16, 4, 8),
        (32, 1, 32),
        (64, 8, 16),
        (128, 1, 128),
    ):
        caps = MSACaps(
            device="cpu",
            max_q_rows=rows,
            max_batch=batch,
            max_page_table_width=pages,
            num_index_heads=heads,
            page_size=page_size,
            max_q_per_request=max_q_per_req,
        )
        plan = plan_msa(
            caps,
            query=torch.empty((rows, heads, 128), dtype=torch.float8_e4m3fn),
            cache=cache,
            page_table=torch.empty((batch, pages), dtype=torch.int32),
            cache_lengths=torch.empty((batch,), dtype=torch.int32),
            cu_seqlens_q=torch.empty((batch + 1,), dtype=torch.int32),
            positions=torch.empty((rows,), dtype=torch.int32),
        )
        plans.append((rows, batch, max_q_per_req, plan))
        jobs_w4.add(plan._compile_jobs(Config(warps=4, block_slots=None), detected))
        jobs_w8.add(plan._compile_jobs(Config(warps=8, block_slots=None), detected))

    # All 6 (rows, batch, max_q_per_request) buckets collapse to 1 CompileJob per warps.
    assert len(jobs_w4) == 1
    assert len(jobs_w8) == 1
    assert jobs_w4 != jobs_w8

    # Live capacities remain preserved on Plan.query and memory_requirements.
    for rows, batch, max_q_per_req, plan in plans:
        assert plan.query.rows == rows
        assert plan.query.batch == batch
        assert plan.query.max_q_per_request == max_q_per_req
        (spec,) = plan.scratch_specs()
        assert spec.nbytes == heads * rows * plan.query.blocks * 4


def _reference_msa(query, cache, page_table, cache_lengths, cu_seqlens_q, positions):
    heads = query.shape[1]
    rows = query.shape[0]
    pages = page_table.shape[1]
    page_size = cache.shape[1]
    blocks = (pages * page_size + 127) // 128
    expected = torch.full((heads, rows, 16), -1, device=query.device, dtype=torch.int32)
    batch = int(cache_lengths.shape[0])
    for req in range(batch):
        key = cache[page_table[req].long()].float().flatten(0, 1)
        tokens = torch.arange(key.shape[0], device=query.device)
        start = int(cu_seqlens_q[req])
        end = int(cu_seqlens_q[req + 1])
        for row in range(start, min(end, rows)):
            pos = int(positions[row])
            if pos < 0:
                continue
            for head in range(heads):
                vals = query[row, head].float() @ key.T
                vals.masked_fill_(
                    (tokens > pos) | (tokens >= int(cache_lengths[req])),
                    -torch.inf,
                )
                ranked = (
                    vals.nan_to_num(nan=-torch.inf, posinf=torch.inf, neginf=-torch.inf)
                    .view(blocks, 128)
                    .amax(-1)
                )
                if pos // 128 < blocks:
                    ranked[pos // 128] = torch.inf
                chosen = []
                for _ in range(16):
                    best = ranked.max()
                    if best == -torch.inf:
                        break
                    idx = int(torch.nonzero(ranked == best).flatten().min())
                    chosen.append(idx)
                    ranked[idx] = -torch.inf
                chosen.sort()
                expected[head, row, : len(chosen)] = torch.tensor(
                    chosen, device=query.device, dtype=torch.int32
                )
    return expected


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_msa_shared_cubins_multi_bucket_cuda_graph_parity(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "triton_msa_dedup"))
    _score.device_caches.clear()
    _select.device_caches.clear()

    device = torch.device("cuda", 0)
    torch.manual_seed(2026)
    heads, pages, page_size = 2, 32, 128
    cache = torch.randn((pages * 2, page_size, 128), device=device).to(
        torch.float8_e4m3fn
    )

    buckets = (
        (1, 1, 1, [0, 1], [1500], [1499]),
        (5, 2, 3, [0, 2, 5], [2048, 3200], [2046, 2047, 3197, 3198, 3199]),
        (
            19,
            3,
            8,
            [0, 5, 12, 18],
            [1024, 2500, 3900],
            [100, 200, 511, 700, 1023]
            + list(range(2493, 2500))
            + list(range(3894, 3900))
            + [-1],
        ),
    )

    prepared_entries = []
    requests = []
    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        for idx, (rows, batch, max_q_per_req, cu_vals, len_vals, pos_vals) in enumerate(
            buckets
        ):
            query = torch.randn((rows, heads, 128), device=device).to(
                torch.float8_e4m3fn
            )
            page_table = (
                torch.arange(batch * pages, device=device, dtype=torch.int32)
                .remainder(pages * 2)
                .view(batch, pages)
                .contiguous()
            )
            cache_lengths = torch.tensor(len_vals, device=device, dtype=torch.int32)
            cu_seqlens_q = torch.tensor(cu_vals, device=device, dtype=torch.int32)
            positions = torch.tensor(pos_vals, device=device, dtype=torch.int32)
            output = torch.full((heads, rows, 16), -9, device=device, dtype=torch.int32)

            caps = MSACaps(
                device=device,
                max_q_rows=rows,
                max_batch=batch,
                max_page_table_width=pages,
                num_index_heads=heads,
                page_size=page_size,
                max_q_per_request=max_q_per_req,
            )
            plan = plan_msa(
                caps,
                query=query,
                cache=cache,
                page_table=page_table,
                cache_lengths=cache_lengths,
                cu_seqlens_q=cu_seqlens_q,
                positions=positions,
            )
            (spec,) = plan.scratch_specs()
            scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)

            def _make_prep(
                q_t=query,
                pt_t=page_table,
                cl_t=cache_lengths,
                cu_t=cu_seqlens_q,
                pos_t=positions,
                out_t=output,
                scr_t=scratch,
            ):
                return lambda state: PreparedCall(
                    run=lambda: state.run(
                        q_t, cache, pt_t, cl_t, cu_t, pos_t, out_t, scr_t
                    ),
                )

            requests.append(plan.request(name=f"msa_b{idx}", prepare_call=_make_prep()))
            prepared_entries.append(
                (
                    plan,
                    query,
                    page_table,
                    cache_lengths,
                    cu_seqlens_q,
                    positions,
                    output,
                    scratch,
                )
            )
        session.prepare(tuple(requests))

        # Exactly 1 _score cubin and 1 _select cubin across all 3 buckets.
        score_count = sum(len(entry[0]) for entry in _score.device_caches.values())
        select_count = sum(len(entry[0]) for entry in _select.device_caches.values())
        assert score_count == 1
        assert select_count == 1

        # Verify bit-exact parity under CUDAGraph replay on every bucket.
        for (
            plan,
            query,
            page_table,
            cache_lengths,
            cu_seqlens_q,
            positions,
            output,
            scratch,
        ) in prepared_entries:
            run_msa(
                plan,
                query=query,
                cache=cache,
                page_table=page_table,
                cache_lengths=cache_lengths,
                cu_seqlens_q=cu_seqlens_q,
                positions=positions,
                output=output,
                scratch=scratch,
            )
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                run_msa(
                    plan,
                    query=query,
                    cache=cache,
                    page_table=page_table,
                    cache_lengths=cache_lengths,
                    cu_seqlens_q=cu_seqlens_q,
                    positions=positions,
                    output=output,
                    scratch=scratch,
                )
            output.fill_(-9)
            g.replay()
            torch.cuda.synchronize()
            expected = _reference_msa(
                query, cache, page_table, cache_lengths, cu_seqlens_q, positions
            )
            torch.testing.assert_close(output, expected, rtol=0, atol=0)
            g.reset()
