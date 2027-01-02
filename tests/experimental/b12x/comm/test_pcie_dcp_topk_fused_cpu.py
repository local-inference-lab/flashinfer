"""CPU unit tests for fused single-kernel replicated PCIe DCP top-k merge.

Validates bit-exact parity against an independent standalone IEEE-754 top-k
oracle (and optionally against ``hyperflare_recipes.components.owner_topk``
when available), exact IEEE-754 bit-order and tie-break semantics, per-peer
valid owner counts, clamp-safe launch geometry, staging capacity and aliasing
bounds, collective slab contract enforcement, ping-pong capture barrier state
transitions across multi-graph capture boundaries, and offline SM120 CuTe DSL
compilation without GPU access.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from b12x.comm.pcie._dcp_topk_cute import (
    _FusedP2PTopKMergeLaunch,
    _MAX_PEERS,
)
from b12x.comm.pcie.pcie_dcp_topk import (
    DEFAULT_FUSED_MAX_ROWS,
    PCIeDCPTopKOwnerExchange,
    _MAX_BLOCKS,
    compute_fused_merge_launch_config,
    dcp_topk_fused_merge_reference,
    owner_stage_reference,
)


class _PreparedStageState:
    def __init__(self, owner, rows, threads=512, block_limit=128):
        self.owner = self.runtime = owner
        self.query = SimpleNamespace(
            surface="DcpTopKOwnerExchange.stage_candidates",
            call=dict(
                rows=rows,
                threads=threads,
                block_limit=block_limit,
                length_aware=False,
            ),
        )

    def require_runtime(self, owner):
        assert owner is self.owner

    def launcher(self):
        return None


class _FakeFusedOwner(PCIeDCPTopKOwnerExchange):
    """CPU test double recording fused and staged launches with reference execution."""

    def __init__(
        self,
        *,
        rank: int = 0,
        world_size: int = 3,
        max_rows: int = 192,
        topk: int = 16,
        max_resident_blocks: int | None = None,
        peer_indices: torch.Tensor | None = None,
        peer_scores: torch.Tensor | None = None,
        fail_next_fused: bool = False,
    ) -> None:
        ptrs = tuple(range(16, 16 * (world_size + 1), 16))
        super().__init__(
            rank=rank,
            world_size=world_size,
            device="cpu",
            signal_ptrs=ptrs,
            staging0_ptrs=tuple(p + 1024 for p in ptrs),
            staging1_ptrs=tuple(p + 4096 for p in ptrs),
            max_rows=max_rows,
            topk=topk,
            counted=False,
            max_resident_blocks=max_resident_blocks,
        )
        shape = (self.max_owner_rows, self.world_size * self.topk)
        self._candidate_views = tuple(
            (
                torch.empty(shape, dtype=torch.int32),
                torch.empty(shape, dtype=torch.float32),
            )
            for _ in range(2)
        )
        self.peer_indices = peer_indices
        self.peer_scores = peer_scores
        self.fail_next_fused = fail_next_fused
        self.fused_calls: list[tuple] = []
        self.stage_calls: list[tuple] = []

    def _launch_stage(
        self,
        launcher,
        local_indices,
        local_scores,
        local_counts=None,
        *,
        slot,
        rows,
        threads,
        blocks,
        wait_for_prior_consumer,
    ):
        del launcher, local_counts
        owner_rows = -(-rows // self.world_size)
        indices, scores = owner_stage_reference(
            torch.stack([local_indices] * self.world_size),
            torch.stack([local_scores] * self.world_size),
            self.rank,
        )
        views = self._candidate_views[slot]
        views[0][:owner_rows].copy_(indices)
        views[1][:owner_rows].copy_(scores)
        self.stage_calls.append((slot, threads, blocks, wait_for_prior_consumer))

    def _launch_fused_merge(
        self,
        launcher,
        local_indices,
        local_scores,
        active,
        out,
        *,
        owner_counts_out,
        slot,
        rows,
        group_records,
        convert_l2g,
        threads,
        blocks,
        wait_for_prior_consumer,
    ):
        del launcher
        if self.fail_next_fused:
            self.fail_next_fused = False
            raise RuntimeError("injected fused launch failure")
        if self.peer_indices is not None and self.peer_scores is not None:
            rank_ids = self.peer_indices[:, :rows].clone()
            rank_sc = self.peer_scores[:, :rows].clone()
            rank_ids[self.rank].copy_(local_indices)
            rank_sc[self.rank].copy_(local_scores)
        else:
            rank_ids = torch.stack([local_indices] * self.world_size)
            rank_sc = torch.stack([local_scores] * self.world_size)
        ref_group = group_records if convert_l2g else 0
        if owner_counts_out is not None:
            ref_out, ref_counts = dcp_topk_fused_merge_reference(
                rank_ids,
                rank_sc,
                active,
                group_records=ref_group,
                return_owner_counts=True,
            )
            out.copy_(ref_out)
            owner_counts_out.copy_(ref_counts)
        else:
            ref_out = dcp_topk_fused_merge_reference(
                rank_ids,
                rank_sc,
                active,
                group_records=ref_group,
                return_owner_counts=False,
            )
            out.copy_(ref_out)
        self.fused_calls.append(
            (
                slot,
                rows,
                threads,
                blocks,
                wait_for_prior_consumer,
                convert_l2g,
                group_records,
                owner_counts_out is not None,
            )
        )


def _simulate_kernel_merge_cpu(
    rank_indices: torch.Tensor,
    rank_scores: torch.Tensor,
    active: torch.Tensor,
    *,
    group_records: int,
    convert_l2g: bool,
    emit_owner_counts: bool,
    grid_x: int,
    threads: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Faithful step-by-step CPU model of ``_FusedP2PTopKMergeLaunch``.

    Mirrors persistent CTA row partitioning (``row = bidx, bidx + gdim, ...``),
    32-lane descending 8-bin warp-0 radix bin selection, CTA prefix-sum
    compaction, and optional per-peer valid owner count emission.
    """
    world_size, rows, topk = (int(v) for v in rank_indices.shape)
    width = world_size * topk
    staging_ids = torch.full((rows, width), -999, dtype=torch.int32)
    staging_bits = torch.zeros((rows, width), dtype=torch.int64)
    rank_bits = rank_scores.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF

    # Step 2: persistent CTA push across all ranks.
    for bidx in range(grid_x):
        row = bidx
        while row < rows:
            for r in range(world_size):
                staging_ids[row, r * topk : (r + 1) * topk] = rank_indices[r, row]
                staging_bits[row, r * topk : (r + 1) * topk] = rank_bits[r, row]
            row += grid_x

    def ordered_key(bits_u32: int) -> int:
        if (bits_u32 & 0x80000000) != 0:
            return bits_u32 ^ 0xFFFFFFFF
        return bits_u32 | 0x80000000

    def maybe_l2g(id_c: int, col: int) -> int:
        if id_c < 0:
            return -1
        if convert_l2g:
            peer = col // topk
            grp = id_c // group_records
            rem = id_c - grp * group_records
            gidx = (grp * world_size + peer) * group_records + rem
            if 0 <= gidx <= 0x7FFF_FFFF:
                return int(gidx)
            return -1
        return id_c

    def radix_select_warp0(
        hist: list[int], prefix: int, remaining: int, shift_digit: int
    ) -> tuple[int, int, int]:
        # Replicate exact 32-lane descending 8-bin chunk scan.
        chunk_sums = [0] * 32
        for lane in range(32):
            chunk_base = (31 - lane) * 8
            chunk_sums[lane] = sum(hist[chunk_base : chunk_base + 8])
        rev_incl = [0] * 32
        running = 0
        for lane in range(32):
            running += chunk_sums[lane]
            rev_incl[lane] = running
        winners = 0
        out = (0, 0, -1)
        for lane in range(32):
            above_chunk = rev_incl[lane] - chunk_sums[lane]
            if above_chunk < remaining <= rev_incl[lane]:
                winners += 1
                chunk_base = (31 - lane) * 8
                running_above = above_chunk
                found = False
                best_bin = 0
                best_cnt = 0
                best_above = 0
                for j in range(7, -1, -1):
                    cnt = hist[chunk_base + j]
                    if (not found) and (running_above + cnt >= remaining):
                        found = True
                        best_bin = chunk_base + j
                        best_cnt = cnt
                        best_above = running_above
                    running_above += cnt
                new_rem = remaining - best_above
                new_prefix = ((prefix << 8) | best_bin) & 0xFFFFFFFF
                new_resolved = shift_digit if best_cnt == new_rem else -1
                out = (new_prefix, new_rem, new_resolved)
        assert winners == 1, f"expected unique winning lane, got {winners}"
        return out

    out_indices = torch.full((rows, topk), -777, dtype=torch.int32)
    out_counts = torch.full((rows, world_size), -777, dtype=torch.int32)

    # Step 4: persistent CTA radix merge.
    for bidx in range(grid_x):
        row = bidx
        while row < rows:
            if int(active[row].item()) == 0:
                out_indices[row].fill_(-1)
                if emit_owner_counts:
                    out_counts[row].zero_()
                row += grid_x
                continue

            hist = [0] * 256
            total_valid = 0
            total_exc = 0
            owner_counts = [0] * world_size
            for col in range(width):
                id_c = int(staging_ids[row, col].item())
                if convert_l2g:
                    bits_u32 = (
                        int(staging_bits[row, col].item()) if id_c >= 0 else 0xFF800000
                    )
                else:
                    bits_u32 = int(staging_bits[row, col].item())
                valid_c = id_c >= 0
                nonfinite_c = (bits_u32 & 0x7FFFFFFF) >= 0x7F800000
                if valid_c:
                    total_valid += 1
                if convert_l2g:
                    if valid_c and nonfinite_c:
                        total_exc += 1
                else:
                    malformed_c = (id_c < 0) and (
                        (id_c != -1) or (bits_u32 != 0xFF800000)
                    )
                    if (valid_c and nonfinite_c) or malformed_c:
                        total_exc += 1
                key = ordered_key(bits_u32)
                hist[(key >> 24) & 0xFF] += 1

            if total_valid <= topk and total_exc == 0:
                emitted = 0
                for base in range(0, width, threads):
                    stride_valid = []
                    for tidx in range(threads):
                        col = base + tidx
                        if col < width:
                            id_c = int(staging_ids[row, col].item())
                            stride_valid.append((col, id_c, id_c >= 0))
                        else:
                            stride_valid.append((col, -1, False))
                    excl = 0
                    for col, id_c, is_v in stride_valid:
                        if is_v:
                            dst = emitted + excl
                            if dst < topk:
                                out_id = maybe_l2g(id_c, col)
                                out_indices[row, dst] = out_id
                                if emit_owner_counts and out_id >= 0:
                                    owner_counts[col // topk] += 1
                            excl += 1
                    emitted += excl
                for k in range(emitted, topk):
                    out_indices[row, k] = -1
                if emit_owner_counts:
                    for p in range(world_size):
                        out_counts[row, p] = owner_counts[p]
            else:
                prefix, remaining, resolved_shift = radix_select_warp0(
                    hist, 0, topk, 24
                )
                for p in range(1, 4):
                    shift_prefix = 32 - p * 8
                    shift_digit = 32 - (p + 1) * 8
                    if resolved_shift < 0:
                        hist = [0] * 256
                        for col in range(width):
                            if convert_l2g:
                                id_c = int(staging_ids[row, col].item())
                                bits_u32 = (
                                    int(staging_bits[row, col].item())
                                    if id_c >= 0
                                    else 0xFF800000
                                )
                            else:
                                bits_u32 = int(staging_bits[row, col].item())
                            key = ordered_key(bits_u32)
                            if (key >> shift_prefix) == prefix:
                                hist[(key >> shift_digit) & 0xFF] += 1
                        prefix, remaining, resolved_shift = radix_select_warp0(
                            hist, prefix, remaining, shift_digit
                        )
                if resolved_shift >= 0:
                    cutoff = (prefix << resolved_shift) & 0xFFFFFFFF
                    needed_ties = topk
                else:
                    cutoff = prefix
                    needed_ties = remaining

                emitted = 0
                ties_seen = 0
                for base in range(0, width, threads):
                    eq_flags = []
                    gt_flags = []
                    ids_stride = []
                    for tidx in range(threads):
                        col = base + tidx
                        if col < width:
                            id_c = int(staging_ids[row, col].item())
                            if convert_l2g:
                                bits_u32 = (
                                    int(staging_bits[row, col].item())
                                    if id_c >= 0
                                    else 0xFF800000
                                )
                            else:
                                bits_u32 = int(staging_bits[row, col].item())
                            key = ordered_key(bits_u32)
                            gt_flags.append(key > cutoff)
                            eq_flags.append(key == cutoff)
                            ids_stride.append(id_c)
                        else:
                            gt_flags.append(False)
                            eq_flags.append(False)
                            ids_stride.append(-1)
                    eq_prefix = 0
                    acc_flags = []
                    for tidx in range(threads):
                        if eq_flags[tidx]:
                            eq_prefix += 1
                        tie_rank = ties_seen + eq_prefix
                        acc_flags.append(
                            gt_flags[tidx]
                            or (eq_flags[tidx] and tie_rank <= needed_ties)
                        )
                    acc_excl = 0
                    for tidx in range(threads):
                        if acc_flags[tidx]:
                            dst = emitted + acc_excl
                            if dst < topk:
                                out_id = maybe_l2g(ids_stride[tidx], base + tidx)
                                out_indices[row, dst] = out_id
                                if emit_owner_counts and out_id >= 0:
                                    owner_counts[(base + tidx) // topk] += 1
                            acc_excl += 1
                    emitted += acc_excl
                    ties_seen += eq_prefix
                if emit_owner_counts:
                    for p in range(world_size):
                        out_counts[row, p] = owner_counts[p]
            row += grid_x

    return out_indices, out_counts


def _standalone_owner_topk_oracle(
    rank_indices: torch.Tensor,
    rank_scores: torch.Tensor,
    active: torch.Tensor,
    *,
    group_records: int,
) -> torch.Tensor:
    """Self-contained exact IEEE-754 top-k oracle independent of radix selection."""
    world_size, rows, topk = (int(v) for v in rank_indices.shape)
    width = world_size * topk
    convert_l2g = group_records > 0
    staged_ids = rank_indices.contiguous().transpose(0, 1).reshape(rows, width)
    staged_bits = (
        rank_scores.contiguous()
        .view(torch.int32)
        .transpose(0, 1)
        .reshape(rows, width)
        .to(torch.int64)
        & 0xFFFFFFFF
    )
    out = torch.full((rows, topk), -1, dtype=torch.int32)

    def _ordered_key(bits: int) -> int:
        return (bits ^ 0xFFFFFFFF) if (bits & 0x80000000) else (bits | 0x80000000)

    def _map_id(id_c: int, col: int) -> int:
        if id_c < 0:
            return -1
        if not convert_l2g:
            return id_c
        peer = col // topk
        grp = id_c // group_records
        rem = id_c - grp * group_records
        gidx = (grp * world_size + peer) * group_records + rem
        return gidx if 0 <= gidx <= 0x7FFF_FFFF else -1

    for row in range(rows):
        if int(active[row].item()) == 0:
            continue
        ids_row = staged_ids[row].tolist()
        bits_row = staged_bits[row].tolist()
        valid_cols: list[int] = []
        has_exc = False
        entries: list[tuple[int, int]] = []
        for col in range(width):
            id_c = int(ids_row[col])
            bits_c = 0xFF800000 if (convert_l2g and id_c < 0) else int(bits_row[col])
            nonfinite = (bits_c & 0x7FFFFFFF) >= 0x7F800000
            if id_c >= 0:
                valid_cols.append(col)
                if nonfinite:
                    has_exc = True
            elif not convert_l2g and (id_c != -1 or bits_c != 0xFF800000):
                has_exc = True
            entries.append((_ordered_key(bits_c), col))

        if len(valid_cols) <= topk and not has_exc:
            for dst_k, col in enumerate(valid_cols):
                out[row, dst_k] = _map_id(int(ids_row[col]), col)
        else:
            # Exact top-k by descending IEEE-754 ordered key, breaking ties by
            # ascending column index, emitted in ascending column index order.
            entries.sort(key=lambda pair: (-pair[0], pair[1]))
            chosen_cols = sorted(col for _, col in entries[:topk])
            for dst_k, col in enumerate(chosen_cols):
                out[row, dst_k] = _map_id(int(ids_row[col]), col)
    return out


def _hyperflare_owner_topk_oracle(
    owner_topk_mod,
    rank_indices: torch.Tensor,
    rank_scores: torch.Tensor,
    active: torch.Tensor,
    *,
    group_records: int,
) -> torch.Tensor:
    """Invoke ``hyperflare_recipes.components.owner_topk._owner_topk_fused_cpu`` across all owners."""
    world_size, rows, topk = (int(v) for v in rank_indices.shape)
    owner_rows = -(-rows // world_size)
    active_bool = active.to(torch.bool).contiguous()
    parts = []
    for owner in range(world_size):
        staged_ids, staged_scores = owner_stage_reference(
            rank_indices, rank_scores, owner
        )
        owner_out = torch.empty((owner_rows, topk), dtype=torch.int32)
        owner_topk_mod._owner_topk_fused_cpu(
            staged_ids,
            staged_scores,
            None,
            active_bool,
            torch.tensor([owner], dtype=torch.int64),
            owner_out,
            rows=rows,
            owner_rows=owner_rows,
            world=world_size,
            local_topk=topk,
            topk=topk,
            encode_bf16=False,
            group_records=group_records,
        )
        parts.append(owner_out)
    return torch.cat(parts, dim=0)[:rows]


@pytest.mark.parametrize("world_size", [2, 3, 4, 8])
@pytest.mark.parametrize("rows,topk", [(1, 16), (5, 64), (16, 512)])
@pytest.mark.parametrize("group_records", [0, 8, 16])
def test_fused_reference_matches_owner_topk_cpu_oracle_random(
    world_size: int,
    rows: int,
    topk: int,
    group_records: int,
):
    gen = torch.Generator().manual_seed(
        1000 * world_size + 17 * rows + topk + group_records
    )
    rank_indices = torch.randint(
        0, 50_000, (world_size, rows, topk), dtype=torch.int32, generator=gen
    )
    rank_scores = torch.randn(
        (world_size, rows, topk), dtype=torch.float32, generator=gen
    )
    # Mix in invalid (-1, -inf) entries on roughly a third of rows to exercise
    # both underfull and overfull paths.
    for r in range(rows):
        if r % 3 == 0:
            keep = max(0, (topk // world_size) - 2)
            rank_indices[:, r, keep:] = -1
            rank_scores[:, r, keep:] = -float("inf")
    active = torch.ones((rows,), dtype=torch.bool)
    if rows > 1:
        active[-1] = False

    got_ids, got_counts = dcp_topk_fused_merge_reference(
        rank_indices,
        rank_scores,
        active,
        group_records=group_records,
        return_owner_counts=True,
    )
    expected_ids = _standalone_owner_topk_oracle(
        rank_indices, rank_scores, active, group_records=group_records
    )

    assert torch.equal(got_ids, expected_ids)
    # Verify owner_counts invariants on every row.
    for row in range(rows):
        if not bool(active[row].item()):
            assert (got_ids[row] == -1).all()
            assert (got_counts[row] == 0).all()
        else:
            valid = got_ids[row] >= 0
            assert int(got_counts[row].sum().item()) == int(valid.sum().item())
            if group_records > 0 and bool(valid.any().item()):
                owners = (
                    got_ids[row][valid].to(torch.int64) // group_records
                ) % world_size
                expected_counts = torch.bincount(owners, minlength=world_size).to(
                    torch.int32
                )
                assert torch.equal(got_counts[row], expected_counts)


def test_fused_reference_matches_owner_topk_cpu_oracle_k2048():
    gen = torch.Generator().manual_seed(2048)
    world_size, rows, topk = 3, 5, 2048
    rank_indices = torch.randint(
        0, 200_000, (world_size, rows, topk), dtype=torch.int32, generator=gen
    )
    rank_scores = torch.randn(
        (world_size, rows, topk), dtype=torch.float32, generator=gen
    )
    active = torch.tensor([True, True, False, True, True], dtype=torch.bool)

    got_ids, got_counts = dcp_topk_fused_merge_reference(
        rank_indices, rank_scores, active, group_records=16, return_owner_counts=True
    )
    expected_ids = _standalone_owner_topk_oracle(
        rank_indices, rank_scores, active, group_records=16
    )

    assert torch.equal(got_ids, expected_ids)
    assert (got_counts[2] == 0).all()
    for row in (0, 1, 3, 4):
        assert int(got_counts[row].sum().item()) == topk


def test_fused_reference_matches_hyperflare_recipes_owner_topk_oracle():
    """Optional cross-repo parity check against hyperflare_recipes._owner_topk_fused_cpu."""
    owner_topk_mod = pytest.importorskip("hyperflare_recipes.components.owner_topk")
    gen = torch.Generator().manual_seed(4242)
    for world_size, rows, topk, group_records in (
        (3, 5, 64, 16),
        (3, 5, 512, 8),
        (3, 4, 2048, 16),
        (4, 6, 64, 0),
    ):
        rank_indices = torch.randint(
            0, 50_000, (world_size, rows, topk), dtype=torch.int32, generator=gen
        )
        rank_scores = torch.randn(
            (world_size, rows, topk), dtype=torch.float32, generator=gen
        )
        rank_indices[:, 0, topk // 4 :] = -1
        rank_scores[:, 0, topk // 4 :] = -float("inf")
        active = torch.ones((rows,), dtype=torch.bool)
        active[-1] = False

        got_ids = dcp_topk_fused_merge_reference(
            rank_indices,
            rank_scores,
            active,
            group_records=group_records,
            return_owner_counts=False,
        )
        expected_ids = _hyperflare_owner_topk_oracle(
            owner_topk_mod,
            rank_indices,
            rank_scores,
            active,
            group_records=group_records,
        )
        assert torch.equal(got_ids, expected_ids)


def _bit_tensor(words: list[int]) -> torch.Tensor:
    return torch.tensor(
        [w - (1 << 32) if w >= (1 << 31) else w for w in words],
        dtype=torch.int32,
    ).view(torch.float32)


@pytest.mark.parametrize("group_records", [0, 16])
@pytest.mark.parametrize("grid_x", [1, 2, 3, 5, 11])
def test_kernel_model_and_reference_match_oracle_on_ieee754_and_tie_edge_cases(
    group_records: int,
    grid_x: int,
):
    world_size, rows, topk = 3, 11, 8
    rank_indices = torch.full((world_size, rows, topk), -1, dtype=torch.int32)
    rank_scores = torch.full(
        (world_size, rows, topk), -float("inf"), dtype=torch.float32
    )
    active = torch.ones((rows,), dtype=torch.bool)

    # Row 0: inactive row with high finite scores.
    active[0] = False
    rank_indices[:, 0, :] = 42
    rank_scores[:, 0, :] = 99.0

    # Row 1: empty active row (total_valid == 0, total_exc == 0).
    # Already (-1, -inf).

    # Row 2: underfull ordinary row (total_valid = 5 < topk = 8), scattered across ranks.
    rank_indices[0, 2, 3] = 100
    rank_scores[0, 2, 3] = -5.0
    rank_indices[1, 2, 0] = 200
    rank_scores[1, 2, 0] = 1.0
    rank_indices[1, 2, 7] = 201
    rank_scores[1, 2, 7] = -100.0
    rank_indices[2, 2, 2] = 300
    rank_scores[2, 2, 2] = 0.0
    rank_indices[2, 2, 5] = 301
    rank_scores[2, 2, 5] = 3.5

    # Row 3: exact boundary underfull ordinary row (total_valid == topk == 8).
    for r in range(world_size):
        cnt = 3 if r < 2 else 2
        for k in range(cnt):
            rank_indices[r, 3, k * 2] = r * 100 + k
            rank_scores[r, 3, k * 2] = float(r - k)

    # Row 4: all-ties row (identical score across all 24 candidates -> must pick rank 0 columns 0..7).
    for r in range(world_size):
        rank_indices[r, 4] = torch.arange(r * 100, r * 100 + topk, dtype=torch.int32)
        rank_scores[r, 4].fill_(1.25)

    # Row 5: partial cutoff ties across ranks + signed zeros (+0.0 vs -0.0).
    for r in range(world_size):
        rank_indices[r, 5] = torch.arange(r * 100, r * 100 + topk, dtype=torch.int32)
    # 4 strictly above (+0.0), 8 tied at -0.0, rest negative.
    rank_scores[0, 5] = _bit_tensor(
        [
            0x00000000,
            0x80000000,
            0xBF800000,
            0x80000000,
            0xBF800000,
            0x00000000,
            0x80000000,
            0xBF800000,
        ]
    )
    rank_scores[1, 5] = _bit_tensor(
        [
            0x80000000,
            0x00000000,
            0x80000000,
            0xBF800000,
            0x80000000,
            0xBF800000,
            0xBF800000,
            0xBF800000,
        ]
    )
    rank_scores[2, 5] = _bit_tensor(
        [
            0x00000000,
            0x80000000,
            0x80000000,
            0xBF800000,
            0xBF800000,
            0xBF800000,
            0xBF800000,
            0xBF800000,
        ]
    )

    # Row 6: IEEE-754 special values (+qNaN payloads, +inf, -inf, -qNaN, subnormals).
    for r in range(world_size):
        rank_indices[r, 6] = torch.arange(r * 1000, r * 1000 + topk, dtype=torch.int32)
    rank_scores[0, 6] = _bit_tensor(
        [
            0x7FC01234,
            0x7FC00001,
            0x7F800000,
            0x7F7FFFFF,
            0x00000001,
            0x00000000,
            0x80000000,
            0x80000001,
        ]
    )
    rank_scores[1, 6] = _bit_tensor(
        [
            0xFF800000,
            0xFFC00001,
            0xFFFFFFFF,
            0x7FFFFFFF,
            0x3F800000,
            0xBF800000,
            0x7FC01234,
            0x7F800000,
        ]
    )
    rank_scores[2, 6] = _bit_tensor(
        [
            0x40000000,
            0xC0000000,
            0x00000002,
            0x7FC00002,
            0xFF7FFFFF,
            0x3F000000,
            0xBF000000,
            0x7F800001,
        ]
    )

    # Row 7: malformed negative IDs (e.g. id=-2 with -inf, id=-1 with +inf / +5.0)
    # under underfull valid count (tests L2G canonicalization vs non-L2G malformed fallback).
    rank_indices[0, 7, 0] = 10
    rank_scores[0, 7, 0] = 1.0
    rank_indices[0, 7, 1] = -2
    rank_scores[0, 7, 1] = -float("inf")
    rank_indices[1, 7, 0] = -1
    rank_scores[1, 7, 0] = float("inf")
    rank_indices[1, 7, 2] = 20
    rank_scores[1, 7, 2] = 2.0
    rank_indices[2, 7, 1] = -3
    rank_scores[2, 7, 1] = 10.0
    rank_indices[2, 7, 3] = 30
    rank_scores[2, 7, 3] = -1.0

    # Row 8: exceptional underfull row (valid +inf with only 3 valid IDs total ->
    # radix select accepts 3 valid IDs + 5 (-1, -inf) padding slots; owner_counts
    # must count only the 3 valid IDs!).
    rank_indices[0, 8, 5] = 77
    rank_scores[0, 8, 5] = float("inf")
    rank_indices[1, 8, 2] = 88
    rank_scores[1, 8, 2] = -2.0
    rank_indices[2, 8, 6] = 99
    rank_scores[2, 8, 6] = 0.5

    # Row 9: early exit at pass 0 (exact 8 entries in MSB bin 0xC0, rest in 0xBF).
    for r in range(world_size):
        rank_indices[r, 9] = torch.arange(r * 50, r * 50 + topk, dtype=torch.int32)
        rank_scores[r, 9] = _bit_tensor([0x3F800000] * topk)
    rank_scores[0, 9, :3] = _bit_tensor([0x40000001, 0x40000002, 0x40000003])
    rank_scores[1, 9, :3] = _bit_tensor([0x40000004, 0x40000005, 0x40000006])
    rank_scores[2, 9, :2] = _bit_tensor([0x40000007, 0x40000008])

    # Row 10: early exit at pass 2 (all keys share top 16 bits, split at byte 2).
    for r in range(world_size):
        rank_indices[r, 10] = torch.arange(r * 70, r * 70 + topk, dtype=torch.int32)
        rank_scores[r, 10] = _bit_tensor([0x3F800100 + k for k in range(topk)])
    rank_scores[0, 10, :4] = _bit_tensor(
        [0x3F80FF10, 0x3F80FF11, 0x3F80FF12, 0x3F80FF13]
    )
    rank_scores[2, 10, :4] = _bit_tensor(
        [0x3F80FF20, 0x3F80FF21, 0x3F80FF22, 0x3F80FF23]
    )

    expected_ids = _standalone_owner_topk_oracle(
        rank_indices, rank_scores, active, group_records=group_records
    )
    ref_ids, ref_counts = dcp_topk_fused_merge_reference(
        rank_indices,
        rank_scores,
        active,
        group_records=group_records,
        return_owner_counts=True,
    )
    sim_ids, sim_counts = _simulate_kernel_merge_cpu(
        rank_indices,
        rank_scores,
        active,
        group_records=group_records if group_records > 0 else 1,
        convert_l2g=group_records > 0,
        emit_owner_counts=True,
        grid_x=grid_x,
        threads=32,
    )

    assert torch.equal(ref_ids, expected_ids)
    assert torch.equal(sim_ids, expected_ids)
    assert torch.equal(sim_counts, ref_counts)
    # Row 8: exceptional underfull row must report exact valid counts [1, 1, 1].
    assert ref_counts[8].tolist() == [1, 1, 1]
    assert sim_counts[8].tolist() == [1, 1, 1]
    # Row 0: inactive row must report [0, 0, 0].
    assert ref_counts[0].tolist() == [0, 0, 0]
    # Row 4: all-ties picks rank 0's 8 columns -> counts [8, 0, 0].
    assert ref_counts[4].tolist() == [8, 0, 0]


def test_uint8_active_mask_matches_bool_active_mask():
    gen = torch.Generator().manual_seed(77)
    rank_indices = torch.randint(0, 1000, (3, 4, 16), dtype=torch.int32, generator=gen)
    rank_scores = torch.randn((3, 4, 16), dtype=torch.float32, generator=gen)
    active_bool = torch.tensor([True, False, True, True], dtype=torch.bool)
    active_u8 = torch.tensor([1, 0, 7, 255], dtype=torch.uint8)

    ids_b, cnt_b = dcp_topk_fused_merge_reference(
        rank_indices,
        rank_scores,
        active_bool,
        group_records=16,
        return_owner_counts=True,
    )
    ids_u, cnt_u = dcp_topk_fused_merge_reference(
        rank_indices, rank_scores, active_u8, group_records=16, return_owner_counts=True
    )
    assert torch.equal(ids_b, ids_u)
    assert torch.equal(cnt_b, cnt_u)


def test_compute_fused_merge_launch_config_is_clamp_safe():
    # Default thread selection: 256 for topk <= 512, 512 for topk > 512.
    assert compute_fused_merge_launch_config(
        rows=5, topk=512, max_resident_blocks=188
    ) == (256, 5)
    assert compute_fused_merge_launch_config(
        rows=16, topk=512, max_resident_blocks=188
    ) == (256, 16)
    assert compute_fused_merge_launch_config(
        rows=5, topk=2048, max_resident_blocks=188
    ) == (512, 5)
    assert compute_fused_merge_launch_config(
        rows=16, topk=2048, max_resident_blocks=188
    ) == (512, 16)

    # Reduced visible-SM clamping (Principle 11): grid never exceeds max_resident_blocks.
    assert compute_fused_merge_launch_config(
        rows=16, topk=512, max_resident_blocks=4
    ) == (256, 4)
    assert compute_fused_merge_launch_config(
        rows=16, topk=2048, max_resident_blocks=1
    ) == (512, 1)
    assert compute_fused_merge_launch_config(
        rows=16, topk=512, block_limit=6, max_resident_blocks=12
    ) == (256, 6)
    assert compute_fused_merge_launch_config(
        rows=16, topk=512, block_limit=12, max_resident_blocks=6
    ) == (256, 6)

    # Reject invalid parameters (including booleans).
    with pytest.raises(ValueError, match="rows"):
        compute_fused_merge_launch_config(rows=0, topk=512)
    with pytest.raises(ValueError, match="rows"):
        compute_fused_merge_launch_config(rows=True, topk=512)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="multiple of 4"):
        compute_fused_merge_launch_config(rows=4, topk=6)
    with pytest.raises(ValueError, match="threads"):
        compute_fused_merge_launch_config(rows=4, topk=512, threads=16)
    with pytest.raises(ValueError, match="block_limit"):
        compute_fused_merge_launch_config(rows=4, topk=512, block_limit=_MAX_BLOCKS + 1)
    with pytest.raises(ValueError, match="max_resident_blocks"):
        compute_fused_merge_launch_config(rows=4, topk=512, max_resident_blocks=0)


def test_fused_row_capacity_enforces_zero_extra_peer_memory_bounds():
    # max_rows=192, world=3 -> max_owner_rows=64 -> fits default 16 and up to 64.
    owner_192 = _FakeFusedOwner(world_size=3, max_rows=192, topk=512)
    assert owner_192.max_owner_rows == 64
    assert owner_192.fused_row_capacity() == DEFAULT_FUSED_MAX_ROWS == 16
    assert owner_192.fused_row_capacity(64) == 64
    assert owner_192.fused_row_capacity(128) == 64

    # max_rows=64, world=3 -> max_owner_rows=22 -> fits 16 and up to 22.
    owner_64 = _FakeFusedOwner(world_size=3, max_rows=64, topk=512)
    assert owner_64.max_owner_rows == 22
    assert owner_64.fused_row_capacity() == 16
    assert owner_64.fused_row_capacity(32) == 22

    # max_rows=8, world=2 -> max_owner_rows=4 -> capped strictly at 4 (< default 16).
    owner_8 = _FakeFusedOwner(world_size=2, max_rows=8, topk=16)
    assert owner_8.max_owner_rows == 4
    assert owner_8.fused_row_capacity() == 4

    ids5 = torch.zeros((5, 16), dtype=torch.int32)
    sc5 = torch.zeros((5, 16), dtype=torch.float32)
    act5 = torch.ones((5,), dtype=torch.bool)
    out5 = torch.empty((5, 16), dtype=torch.int32)
    with pytest.raises(ValueError, match="fused_merge rows"):
        owner_8.fused_merge(ids5, sc5, act5, out5)


def test_eager_fused_merge_alternates_ping_pong_slots_without_extra_barriers():
    owner = _FakeFusedOwner(world_size=3, max_rows=192, topk=16, max_resident_blocks=4)
    ids = torch.arange(80, dtype=torch.int32).reshape(5, 16)
    scores = torch.arange(80, dtype=torch.float32).reshape(5, 16)
    active = torch.ones((5,), dtype=torch.bool)
    out = torch.empty((5, 16), dtype=torch.int32)
    counts = torch.empty((5, 3), dtype=torch.int32)

    for _ in range(4):
        got_out, got_counts = owner.fused_merge(
            ids, scores, active, out, group_records=16, owner_counts_out=counts
        )
        assert got_out is out
        assert got_counts is counts

    assert owner._graph_slot is None
    # Clamped grid: min(rows=5, max_resident_blocks=4) == 4.
    assert [(c[0], c[3], c[4]) for c in owner.fused_calls] == [
        (0, 4, False),
        (1, 4, False),
        (0, 4, False),
        (1, 4, False),
    ]


@pytest.mark.parametrize("num_calls", [1, 3, 5, 8])
def test_capture_fused_merge_ping_pong_barriers_for_single_odd_and_even_graphs(
    monkeypatch,
    num_calls: int,
):
    owner = _FakeFusedOwner(world_size=3, max_rows=192, topk=16)
    ids = torch.arange(80, dtype=torch.int32).reshape(5, 16)
    scores = torch.arange(80, dtype=torch.float32).reshape(5, 16)
    active = torch.ones((5,), dtype=torch.bool)
    out = torch.empty((5, 16), dtype=torch.int32)

    capturing = True
    capture_id = 101
    monkeypatch.setattr(
        "b12x.comm.pcie.pcie_dcp_topk._is_current_stream_capturing",
        lambda _dev: capturing,
    )
    monkeypatch.setattr(
        "b12x.comm.pcie.pcie_dcp_topk._current_stream_capture_id",
        lambda _dev: capture_id if capturing else None,
    )

    with owner.capture():
        for _ in range(num_calls):
            owner.fused_merge(ids, scores, active, out, group_records=16)

    # Never pins _graph_slot; Call 0 waits, Call 1..N-1 alternate with wait=False.
    assert owner._graph_slot is None
    assert owner._capture_context_depth == 0
    assert owner._capture_call_count == 0
    assert owner._capture_last_slot is None
    assert owner._capture_had_captured_op is False
    assert owner._has_captured_graph is True

    expected = [(idx % 2, idx == 0) for idx in range(num_calls)]
    assert [(c[0], c[4]) for c in owner.fused_calls] == expected

    # A second graph capture on the same channel resets capture tracking so its
    # Call 0 again emits an entry barrier, followed by ping-pong wait=False.
    owner.fused_calls.clear()
    with owner.capture():
        owner.fused_merge(ids, scores, active, out, group_records=16)
        owner.fused_merge(ids, scores, active, out, group_records=16)
    start_slot = num_calls % 2
    assert [(c[0], c[4]) for c in owner.fused_calls] == [
        (start_slot, True),
        (start_slot ^ 1, False),
    ]

    # Subsequent eager call outside capture conservatively waits because prior
    # CUDA graph replays execute outside Python.
    capturing = False
    owner.fused_calls.clear()
    owner.fused_merge(ids, scores, active, out, group_records=16)
    assert [(c[0], c[4]) for c in owner.fused_calls] == [(start_slot, True)]


def test_capture_warmup_before_stream_capture_still_guards_first_captured_node(
    monkeypatch,
):
    owner = _FakeFusedOwner(world_size=3, max_rows=192, topk=16)
    ids = torch.arange(64, dtype=torch.int32).reshape(4, 16)
    scores = ids.float()
    active = torch.ones((4,), dtype=torch.bool)
    out = torch.empty((4, 16), dtype=torch.int32)

    capturing = False
    monkeypatch.setattr(
        "b12x.comm.pcie.pcie_dcp_topk._is_current_stream_capturing",
        lambda _dev: capturing,
    )
    monkeypatch.setattr(
        "b12x.comm.pcie.pcie_dcp_topk._current_stream_capture_id",
        lambda _dev: 303 if capturing else None,
    )

    with owner.capture():
        # Eager call inside capture context before CUDA graph recording begins.
        owner.fused_merge(ids, scores, active, out)
        capturing = True
        # First real captured node must still wait for prior consumers on replay.
        owner.fused_merge(ids, scores, active, out)
        # Second real captured node alternates slot with wait=False.
        owner.fused_merge(ids, scores, active, out)

    assert [(c[0], c[4]) for c in owner.fused_calls] == [
        (0, True),
        (1, True),
        (0, False),
    ]


def test_mixed_stage_candidates_and_fused_merge_in_capture_stays_race_free(
    monkeypatch,
):
    monkeypatch.setattr(
        "b12x.comm.pcie.pcie_dcp_topk.require_prepared", lambda plan, *_: plan
    )
    owner = _FakeFusedOwner(world_size=3, max_rows=192, topk=16)
    ids = torch.arange(64, dtype=torch.int32).reshape(4, 16)
    scores = ids.float()
    active = torch.ones((4,), dtype=torch.bool)
    out = torch.empty((4, 16), dtype=torch.int32)
    stage_plan = _PreparedStageState(owner, rows=4)

    monkeypatch.setattr(
        "b12x.comm.pcie.pcie_dcp_topk._is_current_stream_capturing",
        lambda _dev: True,
    )
    monkeypatch.setattr(
        "b12x.comm.pcie.pcie_dcp_topk._current_stream_capture_id",
        lambda _dev: 404,
    )

    with owner.capture(plan=stage_plan):
        # Call 0: stage_candidates pins _graph_slot = 0 with wait=True.
        owner.stage_candidates(ids, scores, plan=stage_plan)
        # Call 1: fused_merge immediately after stage_candidates must wait=True
        # (even if slot differs, and here slot == 0 == _capture_last_slot too).
        owner.fused_merge(ids, scores, active, out)
        # Call 2: next fused_merge alternates to slot 1 with wait=False.
        owner.fused_merge(ids, scores, active, out)
        # Call 3: stage_candidates reuses pinned _graph_slot = 0 with wait=True.
        owner.stage_candidates(ids, scores, plan=stage_plan)
        # Call 4: fused_merge immediately after stage_candidates waits=True
        # even though _next_slot is 0 == _capture_last_slot.
        owner.fused_merge(ids, scores, active, out)

    assert owner._graph_slot == 0
    assert [(c[0], c[3]) for c in owner.stage_calls] == [(0, True), (0, True)]
    assert [(c[0], c[4]) for c in owner.fused_calls] == [
        (0, True),
        (1, False),
        (0, True),
    ]


def test_fused_merge_requires_capture_context_and_is_transactional_on_error(
    monkeypatch,
):
    owner = _FakeFusedOwner(world_size=3, max_rows=192, topk=16)
    ids = torch.arange(64, dtype=torch.int32).reshape(4, 16)
    scores = ids.float()
    active = torch.ones((4,), dtype=torch.bool)
    out = torch.empty((4, 16), dtype=torch.int32)

    monkeypatch.setattr(
        "b12x.comm.pcie.pcie_dcp_topk._is_current_stream_capturing",
        lambda _dev: True,
    )
    with pytest.raises(RuntimeError, match="owner.capture"):
        owner.fused_merge(ids, scores, active, out)

    # Overlapping capture contexts are rejected.
    with owner.capture():
        with pytest.raises(RuntimeError, match="overlapping"):
            with owner.capture():
                pass

    # Transactional state preservation if launch raises.
    monkeypatch.setattr(
        "b12x.comm.pcie.pcie_dcp_topk._is_current_stream_capturing",
        lambda _dev: False,
    )
    owner.fail_next_fused = True
    prev_state = (
        owner._next_slot,
        owner._last_slot,
        owner._has_captured_graph,
        owner._capture_call_count,
    )
    with pytest.raises(RuntimeError, match="injected fused launch failure"):
        owner.fused_merge(ids, scores, active, out)
    assert (
        owner._next_slot,
        owner._last_slot,
        owner._has_captured_graph,
        owner._capture_call_count,
    ) == prev_state


def test_fused_merge_validates_contracts_and_rejects_storage_overlap():
    owner = _FakeFusedOwner(world_size=3, max_rows=192, topk=16)
    ids = torch.zeros((4, 16), dtype=torch.int32)
    scores = torch.zeros((4, 16), dtype=torch.float32)
    active = torch.ones((4,), dtype=torch.bool)
    out = torch.empty((4, 16), dtype=torch.int32)
    counts = torch.empty((4, 3), dtype=torch.int32)

    with pytest.raises(ValueError, match="group_records"):
        owner.fused_merge(ids, scores, active, out, group_records=-1)
    with pytest.raises(ValueError, match="group_records"):
        owner.fused_merge(ids, scores, active, out, group_records=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="local_indices must be int32"):
        owner.fused_merge(ids.float(), scores, active, out)
    with pytest.raises(ValueError, match="local_scores must be float32"):
        owner.fused_merge(ids, scores.bfloat16(), active, out)
    with pytest.raises(ValueError, match="active must be bool or uint8"):
        owner.fused_merge(ids, scores, active.to(torch.int32), out)
    with pytest.raises(ValueError, match="out must be int32"):
        owner.fused_merge(ids, scores, active, out.float())
    with pytest.raises(ValueError, match="contiguous"):
        owner.fused_merge(
            ids, scores, active, torch.empty((4, 32), dtype=torch.int32)[:, :16]
        )
    with pytest.raises(ValueError, match="owner_counts_out"):
        owner.fused_merge(ids, scores, active, out, owner_counts_out=counts[:, :2])
    with pytest.raises(ValueError, match="out must not overlap"):
        owner.fused_merge(ids, scores, active, ids)
    with pytest.raises(ValueError, match="out must not overlap"):
        owner.fused_merge(ids, scores, active, scores.view(torch.int32))
    flat_buf = torch.empty((128,), dtype=torch.int32)
    out_slice = flat_buf[:64].view(4, 16)
    cnt_overlap = flat_buf[60:72].view(4, 3)
    with pytest.raises(ValueError, match="owner_counts_out must not overlap"):
        owner.fused_merge(ids, scores, active, out_slice, owner_counts_out=cnt_overlap)
    with pytest.raises(ValueError, match="owner_counts_out must not overlap"):
        owner.fused_merge(
            ids, scores, active, out, owner_counts_out=ids.view(-1)[:12].view(4, 3)
        )
    with pytest.raises(ValueError, match="slot must be 0 or 1"):
        owner.fused_merge(ids, scores, active, out, slot=2)

    # prepare_fused_merge_kernel is a validated no-op on CPU.
    owner.prepare_fused_merge_kernel(
        threads=256, convert_l2g=True, emit_owner_counts=False
    )
    with pytest.raises(ValueError, match="threads"):
        owner.prepare_fused_merge_kernel(threads=31)

    owner.close()
    with pytest.raises(RuntimeError, match="closed"):
        owner.fused_merge(ids, scores, active, out)


def test_fused_merge_launcher_argument_forwarding():
    owner = PCIeDCPTopKOwnerExchange(
        rank=1,
        world_size=3,
        device="cpu",
        signal_ptrs=(100, 200, 300),
        staging0_ptrs=(1000, 2000, 3000),
        staging1_ptrs=(5000, 6000, 7000),
        max_rows=192,
        topk=512,
        max_resident_blocks=4,
    )
    ids = torch.zeros((6, 512), dtype=torch.int32)
    scores = torch.zeros((6, 512), dtype=torch.float32)
    active = torch.ones((6,), dtype=torch.bool)
    out = torch.empty((6, 512), dtype=torch.int32)
    counts = torch.empty((6, 3), dtype=torch.int32)
    seen: list[tuple] = []

    def mock_launcher(*args):
        seen.append(args)

    owner.fused_merge(
        ids,
        scores,
        active,
        out,
        group_records=16,
        owner_counts_out=counts,
        launcher=mock_launcher,
    )
    assert len(seen) == 1
    (
        li_ptr,
        ls_ptr,
        act_ptr,
        out_ptr,
        cnt_ptr,
        cand_ptrs,
        sig_ptrs,
        rows,
        group_records,
        plane_elems,
        blocks,
        wait_prior,
    ) = seen[0]
    assert li_ptr == ids.data_ptr()
    assert ls_ptr == scores.data_ptr()
    assert act_ptr == active.data_ptr()
    assert out_ptr == out.data_ptr()
    assert cnt_ptr == counts.data_ptr()
    assert cand_ptrs == (1000, 2000, 3000)
    assert sig_ptrs == (100, 200, 300)
    assert rows == 6
    assert group_records == 16
    assert plane_elems == owner._candidate_plane_elems == 64 * 3 * 512
    assert blocks == 4  # clamped from rows=6 by max_resident_blocks=4
    assert wait_prior is False


@pytest.mark.parametrize(
    "cfg",
    [
        (3, 0, 512, 256, True, False),
        (3, 1, 2048, 512, True, True),
        (2, 0, 16, 32, False, False),
        (8, 3, 512, 256, False, True),
        (16, 15, 512, 256, True, True),
    ],
)
def test_fused_cute_kernel_compiles_offline_sm120a_without_gpu(cfg):
    import cuda.bindings.driver as cuda
    import cutlass.cute as cute
    from cutlass import Uint8, Uint32

    from b12x._lib.utils.pointers import make_ptr

    launch = _FusedP2PTopKMergeLaunch(*cfg)
    u32_16 = make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=16)
    u32_4 = make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4)
    u8_1 = make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=1)
    compiled = cute.compile(
        launch,
        u32_16,
        u32_16,
        u8_1,
        u32_4,
        u32_4,
        *(u32_16 for _ in range(_MAX_PEERS)),
        *(u32_4 for _ in range(_MAX_PEERS)),
        1,
        16,
        1,
        1,
        0,
        cuda.CUstream(0),
        options="--gpu-arch sm_120a --opt-level 3",
        no_jit_engine=True,
    )
    assert compiled is not None


def test_stage_only_graph_capture_latches_graph_flag_and_forces_eager_fused_barrier(
    monkeypatch,
):
    """Stage-only graph capture latches _has_captured_graph and dirties both slots on exit."""
    monkeypatch.setattr(
        "b12x.comm.pcie.pcie_dcp_topk.require_prepared", lambda plan, *_: plan
    )
    owner = _FakeFusedOwner(world_size=3, max_rows=192, topk=16)
    ids = torch.arange(64, dtype=torch.int32).reshape(4, 16)
    scores = ids.float()
    active = torch.ones((4,), dtype=torch.bool)
    out = torch.empty((4, 16), dtype=torch.int32)
    stage_plan = _PreparedStageState(owner, rows=4)

    capturing = True
    capture_id = 101
    monkeypatch.setattr(
        "b12x.comm.pcie.pcie_dcp_topk._is_current_stream_capturing",
        lambda _dev: capturing,
    )
    monkeypatch.setattr(
        "b12x.comm.pcie.pcie_dcp_topk._current_stream_capture_id",
        lambda _dev: capture_id if capturing else None,
    )

    with owner.capture(plan=stage_plan):
        owner.stage_candidates(ids, scores, plan=stage_plan)

    assert owner._has_captured_graph is True
    assert owner._graph_slot == 0
    assert owner._last_slot == -1

    # Eager fused_merge calls after stage-only capture (both outside capture and
    # during eager warmup inside a subsequent capture) must wait on entry.
    capturing = False
    owner.fused_merge(ids, scores, active, out)
    owner.fused_merge(ids, scores, active, out)
    assert [(c[0], c[4]) for c in owner.fused_calls] == [(0, True), (1, True)]

    owner.fused_calls.clear()
    with owner.capture():
        owner.fused_merge(ids, scores, active, out)
        owner.fused_merge(ids, scores, active, out)
    assert [(c[0], c[4]) for c in owner.fused_calls] == [(0, True), (1, True)]

    # Pinning _graph_slot via graph_candidate_views() also requires an entry barrier
    # whenever an eager fused_merge targets the pinned slot.
    owner2 = _FakeFusedOwner(world_size=3, max_rows=192, topk=16)
    owner2.graph_candidate_views(4)
    assert owner2._graph_slot == 0
    owner2.fused_merge(ids, scores, active, out)  # slot 0 == _graph_slot -> wait=True
    owner2.fused_merge(ids, scores, active, out)  # slot 1 != _graph_slot -> wait=False
    owner2.fused_merge(ids, scores, active, out)  # slot 0 == _graph_slot -> wait=True
    assert [(c[0], c[4]) for c in owner2.fused_calls] == [
        (0, True),
        (1, False),
        (0, True),
    ]


def test_multi_graph_capture_ids_in_one_scope_and_mandatory_wait_enforcement(
    monkeypatch,
):
    """Distinct capture_ids inside one capture() scope reset entry barriers; unsafe False is rejected."""
    owner = _FakeFusedOwner(world_size=3, max_rows=192, topk=16)
    ids = torch.arange(64, dtype=torch.int32).reshape(4, 16)
    scores = ids.float()
    active = torch.ones((4,), dtype=torch.bool)
    out = torch.empty((4, 16), dtype=torch.int32)

    state = {"capturing": True, "capture_id": 101}
    monkeypatch.setattr(
        "b12x.comm.pcie.pcie_dcp_topk._is_current_stream_capturing",
        lambda _dev: state["capturing"],
    )
    monkeypatch.setattr(
        "b12x.comm.pcie.pcie_dcp_topk._current_stream_capture_id",
        lambda _dev: state["capture_id"] if state["capturing"] else None,
    )

    with owner.capture():
        # Graph 1 (capture_id=101): call 0 requires wait=True; explicit False fails closed.
        with pytest.raises(ValueError, match="wait_for_prior_consumer=False is unsafe"):
            owner.fused_merge(ids, scores, active, out, wait_for_prior_consumer=False)
        owner.fused_merge(ids, scores, active, out)  # slot 0, wait=True
        # Call 1 in same graph alternates to slot 1: wait=False is allowed.
        owner.fused_merge(
            ids, scores, active, out, wait_for_prior_consumer=False
        )  # slot 1, wait=False

        # Graph 2 (capture_id=202) inside the SAME capture() scope: boundary detected!
        state["capture_id"] = 202
        with pytest.raises(ValueError, match="wait_for_prior_consumer=False is unsafe"):
            owner.fused_merge(ids, scores, active, out, wait_for_prior_consumer=False)
        owner.fused_merge(ids, scores, active, out)  # slot 0, wait=True
        owner.fused_merge(ids, scores, active, out)  # slot 1, wait=False
        # Explicit wait_for_prior_consumer=True forces entry barrier even when optional.
        owner.fused_merge(
            ids, scores, active, out, wait_for_prior_consumer=True
        )  # slot 0, wait=True

    assert [(c[0], c[4]) for c in owner.fused_calls] == [
        (0, True),
        (1, False),
        (0, True),
        (1, False),
        (0, True),
    ]

    # Eager call after capture cannot bypass mandatory barrier with wait_for_prior_consumer=False.
    state["capturing"] = False
    with pytest.raises(ValueError, match="wait_for_prior_consumer=False is unsafe"):
        owner.fused_merge(ids, scores, active, out, wait_for_prior_consumer=False)


def test_from_exchange_group_rejects_mismatched_peer_slab_geometry(monkeypatch):
    """from_exchange_group fails closed with ValueError before IPC allocation on any geometry mismatch."""
    from b12x.comm.pcie import pcie_dcp_topk as topk_mod

    alloc_called: list[tuple] = []

    class _FakeIPC:
        def cudaSetDevice(self, _dev: int):
            pass

    monkeypatch.setattr("torch.distributed.get_rank", lambda group=None: 0)
    monkeypatch.setattr("torch.distributed.get_world_size", lambda group=None: 3)
    monkeypatch.setattr(topk_mod, "get_visible_sm_count", lambda _dev: 188)
    monkeypatch.setattr(
        topk_mod.PCIeOneshotAllReduce,
        "_allocate_shared_buffer",
        staticmethod(lambda *a, **kw: alloc_called.append((a, kw))),
    )

    def _divergent_all_gather(output_list, obj, group=None):
        if isinstance(obj, tuple) and len(obj) == 2 and isinstance(obj[0], tuple):
            raw_geom, sms = obj
            # Peer 1 reports mismatched raw topk (or invalid max_rows=0) before local layout derivation.
            bad_raw = (raw_geom[0], raw_geom[1] * 2, raw_geom[2])
            output_list[:] = [(raw_geom, sms), (bad_raw, 128), (raw_geom, sms)]
        else:
            bad = (
                obj[0] * 2,
                obj[1],
                obj[2],
                obj[3] * 2,
                obj[4] * 2,
                obj[5] * 2,
                obj[6],
            )
            output_list[:] = [obj, bad, obj]

    monkeypatch.setattr("torch.distributed.all_gather_object", _divergent_all_gather)

    with pytest.raises(ValueError, match="peer slab geometry contract differs"):
        PCIeDCPTopKOwnerExchange.from_exchange_group(
            exchange_group=object(),
            device=torch.device("cuda", 0),
            max_rows=192,
            topk=512,
            ipc=_FakeIPC(),
        )
    assert alloc_called == []

    # Asymmetric invalid rank (e.g. rank 0 passes max_rows=0 while peers pass 192)
    # still participates in the raw-geometry collective instead of deadlocking peers.
    def _asym_invalid_gather(output_list, obj, group=None):
        raw_geom, sms = obj
        output_list[:] = [
            (raw_geom, sms),
            ((192, 512, True), 188),
            ((192, 512, True), 188),
        ]

    monkeypatch.setattr("torch.distributed.all_gather_object", _asym_invalid_gather)
    with pytest.raises(ValueError, match="peer slab geometry contract differs"):
        PCIeDCPTopKOwnerExchange.from_exchange_group(
            exchange_group=object(),
            device=torch.device("cuda", 0),
            max_rows=0,
            topk=512,
            ipc=_FakeIPC(),
        )
    assert alloc_called == []


def test_stage_candidates_clamps_blocks_to_max_resident_blocks(monkeypatch):
    """stage_candidates obeys the same _max_resident_blocks SM clamp as fused_merge."""
    monkeypatch.setattr(
        "b12x.comm.pcie.pcie_dcp_topk.require_prepared", lambda plan, *_: plan
    )
    owner = _FakeFusedOwner(world_size=3, max_rows=192, topk=512, max_resident_blocks=3)
    ids = torch.zeros((48, 512), dtype=torch.int32)
    scores = torch.zeros((48, 512), dtype=torch.float32)
    # owner_rows=16, packs_per_row=128 -> owner_packs=2048; threads=128 -> 16 blocks unclamped.
    plan = _PreparedStageState(owner, rows=48, threads=128, block_limit=64)
    owner.stage_candidates(ids, scores, plan=plan)
    assert owner.stage_calls[-1] == (0, 128, 3, False)


def test_fused_merge_rejects_plan_and_active_staging_slot_overlap():
    """fused_merge rejects staging plans and operands overlapping the active staging slot."""
    owner = _FakeFusedOwner(world_size=3, max_rows=192, topk=16)
    owner.counted = True
    owner._count_views = tuple(
        torch.empty((owner.max_owner_rows, owner.world_size), dtype=torch.int32)
        for _ in range(2)
    )
    ids = torch.zeros((4, 16), dtype=torch.int32)
    scores = torch.zeros((4, 16), dtype=torch.float32)
    active = torch.ones((4,), dtype=torch.bool)
    out = torch.empty((4, 16), dtype=torch.int32)
    counts = torch.empty((4, 3), dtype=torch.int32)

    # 1. Rejects non-None plan.
    with pytest.raises(ValueError, match="prepare_fused_merge_kernel"):
        owner.fused_merge(
            ids,
            scores,
            active,
            out,
            plan=_PreparedStageState(owner, rows=4),  # type: ignore[arg-type]
        )

    # 2. Rejects overlap between slot 0 staging views and each user operand.
    slot0_ids_view, slot0_scores_view = owner._candidate_views[0]
    slot0_cnt_view = owner._count_views[0]

    with pytest.raises(
        ValueError, match="local_indices must not overlap active staging slot 0"
    ):
        owner.fused_merge(
            slot0_ids_view.view(-1)[:64].view(4, 16), scores, active, out, slot=0
        )
    with pytest.raises(
        ValueError, match="local_scores must not overlap active staging slot 0"
    ):
        owner.fused_merge(
            ids, slot0_scores_view.view(-1)[:64].view(4, 16), active, out, slot=0
        )
    with pytest.raises(
        ValueError, match="active must not overlap active staging slot 0"
    ):
        owner.fused_merge(
            ids, scores, slot0_ids_view.view(torch.uint8).reshape(-1)[:4], out, slot=0
        )
    with pytest.raises(ValueError, match="out must not overlap active staging slot 0"):
        owner.fused_merge(
            ids, scores, active, slot0_ids_view.view(-1)[:64].view(4, 16), slot=0
        )
    with pytest.raises(
        ValueError, match="owner_counts_out must not overlap active staging slot 0"
    ):
        owner.fused_merge(
            ids,
            scores,
            active,
            out,
            owner_counts_out=slot0_cnt_view[:4],
            slot=0,
        )

    # active and outputs overlapping the inactive ping-pong slot are also rejected
    # because Step 4 reads active and writes outputs after the mid-kernel barrier,
    # when a faster peer may already be pushing the next alternating call into the
    # inactive slot without an entry barrier.
    slot1_ids_view, _ = owner._candidate_views[1]
    with pytest.raises(
        ValueError, match="active must not overlap active staging slot 0"
    ):
        owner.fused_merge(
            ids, scores, slot0_ids_view.view(torch.uint8).reshape(-1)[:4], out, slot=1
        )
    with pytest.raises(
        ValueError, match="active must not overlap active staging slot 1"
    ):
        owner.fused_merge(
            ids, scores, slot1_ids_view.view(torch.uint8).reshape(-1)[:4], out, slot=0
        )
    with pytest.raises(ValueError, match="out must not overlap active staging slot 0"):
        owner.fused_merge(
            ids, scores, active, slot0_ids_view.view(-1)[:64].view(4, 16), slot=1
        )
    with pytest.raises(
        ValueError, match="owner_counts_out must not overlap active staging slot 0"
    ):
        owner.fused_merge(
            ids,
            scores,
            active,
            out,
            owner_counts_out=slot0_cnt_view[:4],
            slot=1,
        )

    # stage_candidates also rejects inputs aliasing the target staging slot.
    with pytest.raises(
        ValueError, match="local_indices must not overlap active staging slot 0"
    ):
        owner._stage_candidates_on_device(
            slot0_ids_view.view(-1)[:64].view(4, 16),
            scores,
            launcher=lambda *args, **kwargs: None,
            threads=128,
            block_limit=8,
        )
    with pytest.raises(
        ValueError, match="local_scores must not overlap active staging slot 0"
    ):
        owner._stage_candidates_on_device(
            ids,
            slot0_scores_view.view(-1)[:64].view(4, 16),
            launcher=lambda *args, **kwargs: None,
            threads=128,
            block_limit=8,
        )


def test_missing_capture_id_enforces_conservative_entry_barriers(monkeypatch):
    """Unavailable capture IDs (101 -> None or None -> None) always force mandatory entry barriers."""
    from b12x.comm.pcie import pcie_dcp_topk as topk_mod

    owner = _FakeFusedOwner(world_size=3, max_rows=24, topk=16)
    monkeypatch.setattr(topk_mod, "_is_current_stream_capturing", lambda _dev: True)

    ids = torch.zeros((4, 16), dtype=torch.int32)
    scores = torch.zeros((4, 16), dtype=torch.float32)
    active = torch.ones((4,), dtype=torch.bool)
    out = torch.empty((4, 16), dtype=torch.int32)

    # Case 1: None -> None inside one capture() scope must wait on EVERY call and reject False.
    monkeypatch.setattr(topk_mod, "_current_stream_capture_id", lambda _dev: None)
    with owner.capture():
        owner.fused_merge(ids, scores, active, out)
        owner.fused_merge(ids, scores, active, out)
        with pytest.raises(ValueError, match="wait_for_prior_consumer=False is unsafe"):
            owner.fused_merge(ids, scores, active, out, wait_for_prior_consumer=False)
    assert [c[4] for c in owner.fused_calls] == [True, True]

    # Case 2: 101 -> None inside one capture() scope must wait on the None call and reject False.
    owner2 = _FakeFusedOwner(world_size=3, max_rows=24, topk=16)
    seq = iter([101, None, None])
    monkeypatch.setattr(topk_mod, "_current_stream_capture_id", lambda _dev: next(seq))
    with owner2.capture():
        owner2.fused_merge(ids, scores, active, out)
        owner2.fused_merge(ids, scores, active, out)
        with pytest.raises(ValueError, match="wait_for_prior_consumer=False is unsafe"):
            owner2.fused_merge(ids, scores, active, out, wait_for_prior_consumer=False)
    assert [c[4] for c in owner2.fused_calls] == [True, True]


def test_l2g_int32_overflow_clamps_consistently_and_compile_guard_short_circuits(
    monkeypatch,
):
    """L2G int32 overflow maps consistently to -1 across reference/model; compile guard returns False."""
    from b12x.comm.pcie import pcie_dcp_topk as topk_mod

    # Local ID 1_000_000_000 at world_size=3 maps to ~3e9 > 0x7FFF_FFFF -> clamped to -1.
    world_size, rows, topk = 3, 2, 4
    rank_ids = torch.full((world_size, rows, topk), -1, dtype=torch.int32)
    rank_scores = torch.full(
        (world_size, rows, topk), -float("inf"), dtype=torch.float32
    )
    # Row 0: underfull ordinary row with 1 valid + 1 overflowing local ID.
    rank_ids[0, 0, 0] = 16
    rank_scores[0, 0, 0] = 1.0
    rank_ids[1, 0, 0] = 1_000_000_000
    rank_scores[1, 0, 0] = 2.0
    # Row 1: overfull row where an overflowing local ID wins top-k by score.
    for r in range(world_size):
        rank_ids[r, 1] = torch.tensor(
            [r * 16 + k for k in range(topk)], dtype=torch.int32
        )
        rank_scores[r, 1] = torch.tensor(
            [float(k) for k in range(topk)], dtype=torch.float32
        )
    rank_ids[2, 1, 0] = 1_000_000_000
    rank_scores[2, 1, 0] = 100.0
    active = torch.tensor([True, True], dtype=torch.bool)

    ref_ids, ref_cnts = dcp_topk_fused_merge_reference(
        rank_ids, rank_scores, active, group_records=16, return_owner_counts=True
    )
    sim_ids, sim_cnts = _simulate_kernel_merge_cpu(
        rank_ids,
        rank_scores,
        active,
        group_records=16,
        convert_l2g=True,
        emit_owner_counts=True,
        grid_x=2,
        threads=32,
    )
    oracle_ids = _standalone_owner_topk_oracle(
        rank_ids, rank_scores, active, group_records=16
    )
    assert torch.equal(ref_ids, oracle_ids)
    assert torch.equal(sim_ids, oracle_ids)
    assert torch.equal(sim_cnts, ref_cnts)
    # Row 0: rank 0 valid ID survives (global 48), rank 1 overflow clamped to -1 and excluded from counts.
    assert ref_ids[0].tolist() == [48, -1, -1, -1]
    assert ref_cnts[0].tolist() == [1, 0, 0]
    # Row 1: rank 2 overflow slot emitted as -1 and excluded from rank 2's valid owner count.
    assert -1 in ref_ids[1].tolist()
    assert int(ref_cnts[1].sum().item()) == topk - 1

    with pytest.raises(ValueError, match="group_records"):
        dcp_topk_fused_merge_reference(
            rank_ids, rank_scores, active, group_records=1 << 31
        )

    # Under torch.compiler.is_compiling() == True, capture helpers short-circuit without touching CUDA.
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    monkeypatch.setattr(
        topk_mod,
        "_raw_is_current_stream_capturing",
        lambda _dev: (_ for _ in ()).throw(
            AssertionError("must not query CUDA during compile")
        ),
    )
    assert topk_mod._is_current_stream_capturing(torch.device("cuda", 0)) is False
    assert topk_mod._current_stream_capture_id(torch.device("cuda", 0)) is None


def test_direct_cuda_init_keeps_max_resident_blocks_rank_invariant_and_from_exchange_group_negotiates(
    monkeypatch,
):
    """Direct CUDA __init__(..., max_resident_blocks=None) stays rank-invariant while from_exchange_group negotiates min SMs in a single collective."""
    from b12x.comm.pcie import pcie_dcp_topk as topk_mod

    monkeypatch.setattr(
        topk_mod,
        "_tensor_from_cuda_pointer",
        lambda ptr, shape, *, dtype, device: torch.empty(shape, dtype=dtype),
    )

    # Direct CUDA __init__ with max_resident_blocks=None must NOT query local SMs.
    monkeypatch.setattr(
        topk_mod,
        "get_visible_sm_count",
        lambda _dev: (_ for _ in ()).throw(
            AssertionError("direct __init__ must not clamp to rank-local SM count")
        ),
    )
    direct_owner = PCIeDCPTopKOwnerExchange(
        rank=0,
        world_size=3,
        device=torch.device("cuda", 0),
        signal_ptrs=(0x1000, 0x2000, 0x3000),
        staging0_ptrs=(0x10000, 0x20000, 0x30000),
        staging1_ptrs=(0x50000, 0x60000, 0x70000),
        max_rows=192,
        topk=512,
        counted=True,
        max_resident_blocks=None,
    )
    assert direct_owner._max_resident_blocks == _MAX_BLOCKS

    # Explicit max_resident_blocks is honored and capped at _MAX_BLOCKS.
    explicit_owner = PCIeDCPTopKOwnerExchange(
        rank=0,
        world_size=3,
        device=torch.device("cuda", 0),
        signal_ptrs=(0x1000, 0x2000, 0x3000),
        staging0_ptrs=(0x10000, 0x20000, 0x30000),
        staging1_ptrs=(0x50000, 0x60000, 0x70000),
        max_rows=192,
        topk=512,
        counted=True,
        max_resident_blocks=24,
    )
    assert explicit_owner._max_resident_blocks == 24

    # from_exchange_group() negotiates min(gathered_sms) in a single all_gather_object
    # and passes explicit max_resident_blocks to __init__.
    class _FakeIPC:
        def cudaSetDevice(self, _dev: int):
            pass

    gather_calls: list[object] = []

    def _negotiate_gather(output_list, obj, group=None):
        gather_calls.append(obj)
        raw_geom, local_sms = obj
        assert local_sms == 188
        output_list[:] = [(raw_geom, 188), (raw_geom, 24), (raw_geom, 128)]

    fake_slab = SimpleNamespace(
        local_ptr=0x100000,
        peer_ptrs=(0x100000, 0x200000, 0x300000),
        remote_ptrs=(0x200000, 0x300000),
    )
    monkeypatch.setattr("torch.distributed.get_rank", lambda group=None: 0)
    monkeypatch.setattr("torch.distributed.get_world_size", lambda group=None: 3)
    monkeypatch.setattr("torch.distributed.all_gather_object", _negotiate_gather)
    monkeypatch.setattr(
        "b12x.comm.pcie.pcie_oneshot._broadcast_gather_object",
        lambda local_obj, group=None: [local_obj, local_obj, local_obj],
    )
    monkeypatch.setattr(topk_mod, "get_visible_sm_count", lambda _dev: 188)
    monkeypatch.setattr(
        topk_mod.PCIeOneshotAllReduce,
        "_allocate_shared_buffer",
        staticmethod(lambda *a, **kw: fake_slab),
    )

    group_owner = PCIeDCPTopKOwnerExchange.from_exchange_group(
        exchange_group=object(),
        device=torch.device("cuda", 0),
        max_rows=192,
        topk=512,
        ipc=_FakeIPC(),
    )
    assert len(gather_calls) == 1
    assert group_owner._max_resident_blocks == 24
