"""SM120 reference, ragged/packed, CUDA-graph, and contract tests for paged_decode tree_mask."""

from __future__ import annotations

import math

import pytest
import torch

from b12x.attention import paged_decode
from b12x.attention.paged_decode._preparation import _compile_key
from b12x.attention.paged_decode._tuning import (
    PagedDecodeConfig,
    PagedDecodeQuery,
    default_config,
)
from b12x.preparation import PreparationSession, PreparedCall

from ..conftest import require_b12x


def _dequant_nvfp4_block16(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Exact PyTorch oracle matching SM120 E2M1 * E4M3 -> BF16 dequant."""
    lut = torch.tensor(
        [
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
            3.0,
            4.0,
            6.0,
            -0.0,
            -0.5,
            -1.0,
            -1.5,
            -2.0,
            -3.0,
            -4.0,
            -6.0,
        ],
        device=packed.device,
        dtype=torch.float32,
    )
    lo = lut[(packed & 0xF).long()]
    hi = lut[((packed >> 4) & 0xF).long()]
    vals = torch.stack((lo, hi), dim=-1).reshape(
        *packed.shape[:-1], packed.shape[-1] * 2
    )
    sf = scales.view(torch.float8_e4m3fn).float().repeat_interleave(16, dim=-1)
    return (vals * sf).to(torch.bfloat16)


def _tree_mask_from_parents(parents: list[int]) -> torch.Tensor:
    """Build int32 ancestor bitmasks from topological parent indices (root 0)."""
    masks: list[int] = []
    for idx, parent in enumerate(parents):
        if idx == 0:
            masks.append(1)
        else:
            assert 0 <= parent < idx
            masks.append(masks[parent] | (1 << idx))
    return torch.tensor(masks, dtype=torch.int32)


def _chain_mask(q_len: int) -> torch.Tensor:
    return torch.tensor([(1 << (i + 1)) - 1 for i in range(q_len)], dtype=torch.int32)


def _star_mask(q_len: int) -> torch.Tensor:
    return _tree_mask_from_parents([0] * q_len)


def _random_tree_mask(q_len: int, seed: int) -> torch.Tensor:
    if q_len == 0:
        return torch.empty(0, dtype=torch.int32)
    gen = torch.Generator().manual_seed(seed)
    parents = [0]
    for i in range(1, q_len):
        parents.append(int(torch.randint(0, i, (1,), generator=gen).item()))
    if q_len >= 3:
        parents[-1] = 0
    return _tree_mask_from_parents(parents)


def _paged_tree_attention_reference(
    *,
    q: torch.Tensor,
    k_cache_bf16: torch.Tensor,
    v_cache_bf16: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    tree_mask: torch.Tensor,
    window_left: int = -1,
    softmax_scale: float | None = None,
) -> torch.Tensor:
    """Exact FP32 reference for ragged/packed paged tree attention."""
    total_q, num_q_heads, head_dim_qk = q.shape
    _, page_size, num_kv_heads, head_dim_vo = v_cache_bf16.shape
    group_size = num_q_heads // num_kv_heads
    scale = (
        float(softmax_scale)
        if softmax_scale is not None
        else 1.0 / math.sqrt(head_dim_qk)
    )
    out = torch.zeros(
        (total_q, num_q_heads, head_dim_vo), dtype=torch.bfloat16, device=q.device
    )
    batch = int(cache_seqlens.shape[0])
    cu_list = cu_seqlens_q.tolist()
    seq_list = cache_seqlens.tolist()
    pt_cpu = page_table.cpu().tolist()
    tm_cpu = tree_mask.cpu().tolist()

    for b in range(batch):
        q_start = cu_list[b]
        q_end = cu_list[b + 1]
        q_len = q_end - q_start
        kv_len = seq_list[b]
        if q_len <= 0 or kv_len <= 0:
            continue
        prefix_len = kv_len - q_len
        num_pages = (kv_len + page_size - 1) // page_size
        pages = pt_cpu[b][:num_pages]
        k_seq = (
            k_cache_bf16[pages].reshape(
                num_pages * page_size, num_kv_heads, head_dim_qk
            )[:kv_len]
        ).float()
        v_seq = (
            v_cache_bf16[pages].reshape(
                num_pages * page_size, num_kv_heads, head_dim_vo
            )[:kv_len]
        ).float()
        k_rep = k_seq.repeat_interleave(group_size, dim=1)
        v_rep = v_seq.repeat_interleave(group_size, dim=1)
        q_seq = q[q_start:q_end].float()
        scores = torch.einsum("qhd,khd->hqk", q_seq, k_rep) * scale

        key_pos = torch.arange(kv_len, device=q.device)
        mask = torch.zeros((q_len, kv_len), dtype=torch.bool, device=q.device)
        for q_local in range(q_len):
            row_mask = key_pos < prefix_len
            bits = int(tm_cpu[q_start + q_local])
            for c in range(q_len):
                if (bits >> c) & 1:
                    row_mask[prefix_len + c] = True
            if window_left >= 0:
                row_mask &= key_pos >= (prefix_len + q_local - window_left)
            mask[q_local] = row_mask

        scores = scores.masked_fill(~mask.unsqueeze(0), float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        probs = torch.nan_to_num(probs, nan=0.0)
        res = torch.einsum("hqk,khd->qhd", probs, v_rep)
        out[q_start:q_end] = res.to(torch.bfloat16)
    return out


def _build_kv_caches(
    *,
    plan: paged_decode.Plan,
    kv_dtype: str,
    num_pages: int,
    page_size: int,
    num_kv_heads: int,
    head_dim: int,
    seed: int,
    device: torch.device,
):
    """Allocate and populate paged KV caches and return their exact dequantized BF16 view."""
    gen = torch.Generator(device=device).manual_seed(seed)
    total_slots = num_pages * page_size
    key_src = (
        torch.randn((total_slots, num_kv_heads, head_dim), generator=gen, device=device)
        * 0.5
    ).to(torch.bfloat16)
    val_src = (
        torch.randn((total_slots, num_kv_heads, head_dim), generator=gen, device=device)
        * 0.5
    ).to(torch.bfloat16)
    slot_mapping = torch.arange(total_slots, dtype=torch.int64, device=device)

    if kv_dtype == "bfloat16":
        k_cache = torch.empty(
            (num_pages, page_size, num_kv_heads, head_dim),
            dtype=torch.bfloat16,
            device=device,
        )
        v_cache = torch.empty_like(k_cache)
        paged_decode.write_kv(
            plan,
            key=key_src,
            value=val_src,
            k_cache=k_cache,
            v_cache=v_cache,
            slot_mapping=slot_mapping,
        )
        return dict(
            k_cache=k_cache,
            v_cache=v_cache,
            k_ref=k_cache,
            v_ref=v_cache,
            extra_bind={},
        )

    if kv_dtype == "float8_e4m3fn":
        k_cache = torch.empty(
            (num_pages, page_size, num_kv_heads, head_dim),
            dtype=torch.float8_e4m3fn,
            device=device,
        )
        v_cache = torch.empty_like(k_cache)
        kd = max(float(key_src.float().abs().amax()) / 448.0, 1e-4)
        vd = max(float(val_src.float().abs().amax()) / 448.0, 1e-4)
        k_descale = torch.tensor([kd], dtype=torch.float32, device=device)
        v_descale = torch.tensor([vd], dtype=torch.float32, device=device)
        paged_decode.write_kv(
            plan,
            key=key_src,
            value=val_src,
            k_cache=k_cache,
            v_cache=v_cache,
            slot_mapping=slot_mapping,
            k_scale=k_descale,
            v_scale=v_descale,
        )
        k_ref = (k_cache.float() * kd).to(torch.bfloat16)
        v_ref = (v_cache.float() * vd).to(torch.bfloat16)
        return dict(
            k_cache=k_cache,
            v_cache=v_cache,
            k_ref=k_ref,
            v_ref=v_ref,
            extra_bind=dict(k_descale=k_descale, v_descale=v_descale),
        )

    assert kv_dtype == "nvfp4_4o6k"
    k_cache = torch.empty(
        (num_pages, page_size, num_kv_heads, head_dim // 2),
        dtype=torch.uint8,
        device=device,
    )
    v_cache = torch.empty_like(k_cache)
    k_scales = torch.empty(
        (num_pages, page_size, num_kv_heads, head_dim // 16),
        dtype=torch.uint8,
        device=device,
    )
    v_scales = torch.empty_like(k_scales)
    paged_decode.write_kv(
        plan,
        key=key_src,
        value=val_src,
        k_cache=k_cache,
        v_cache=v_cache,
        slot_mapping=slot_mapping,
        k_scales=k_scales,
        v_scales=v_scales,
    )
    k_ref = _dequant_nvfp4_block16(k_cache, k_scales)
    v_ref = _dequant_nvfp4_block16(v_cache, v_scales)
    return dict(
        k_cache=k_cache,
        v_cache=v_cache,
        k_ref=k_ref,
        v_ref=v_ref,
        extra_bind=dict(k_scales=k_scales, v_scales=v_scales),
    )


def _prepare_plan(caps: paged_decode.Caps, override: PagedDecodeConfig | None = None):
    plan = paged_decode.plan(caps, override=override)
    session = PreparationSession(device=caps.device, autotune=False, compile_workers=0)
    session.prepare(
        (
            plan.request(
                name="tree_mask_test",
                prepare_call=lambda _state: PreparedCall(run=lambda: None),
            ),
        ),
        autotune=False,
    )
    return plan, session


def _scratch_for(plan: paged_decode.Plan, device: torch.device):
    return [
        torch.empty(spec.shape, dtype=spec.dtype, device=device)
        for spec in plan.scratch_specs()
    ]


@pytest.mark.parametrize("kv_dtype", ["bfloat16", "float8_e4m3fn", "nvfp4_4o6k"])
@pytest.mark.parametrize("split_kv", [False, True], ids=["unsplit", "split_kv"])
def test_paged_decode_tree_mask_ragged_nemotron_geometry(kv_dtype, split_kv):
    """Ragged/packed draft-tree attention parity across BF16, FP8, and NVFP4 KV.

    Uses hybrid Mamba/attention GQA geometry (Hq=32, Hkv=2, D=128, page=128)
    with tightly packed q_lens=[8, 5, 1, 0, 8] (total_q=22) spanning short and
    multi-page contexts (16, 130, 520, 64, 2050) and branching trees with forks
    at depth 0, 1, and 2, chains, and single-node root-only decode.
    """
    require_b12x()
    device = torch.device("cuda")
    hq, hkv, head_dim, page_size = 32, 2, 128, 128
    q_lens = [8, 5, 1, 0, 8]
    cache_seqlens_list = [16, 130, 520, 64, 2050]
    batch = len(q_lens)
    total_q = sum(q_lens)
    max_q = 8

    caps = paged_decode.Caps(
        device=device,
        num_q_heads=hq,
        num_kv_heads=hkv,
        head_dim_qk=head_dim,
        head_dim_vo=head_dim,
        page_size=page_size,
        max_batch=batch,
        max_q_per_req=max_q,
        kv_dtype=kv_dtype,
        has_tree_mask=True,
    )
    base_cfg = default_config(paged_decode.plan(caps).query)
    override = PagedDecodeConfig(
        split_kv=split_kv,
        max_splits=8 if split_kv else 1,
        head_splits=base_cfg.head_splits,
        stage_rows=base_cfg.stage_rows,
        num_stages=base_cfg.num_stages,
        min_tiles_per_split=2 if split_kv else base_cfg.min_tiles_per_split,
    )
    plan, session = _prepare_plan(caps, override=override)
    try:
        width = (max(cache_seqlens_list) + page_size - 1) // page_size
        num_pages = batch * width + 4
        caches = _build_kv_caches(
            plan=plan,
            kv_dtype=kv_dtype,
            num_pages=num_pages,
            page_size=page_size,
            num_kv_heads=hkv,
            head_dim=head_dim,
            seed=17,
            device=device,
        )

        gen = torch.Generator(device=device).manual_seed(29)
        perm = torch.randperm(
            num_pages, generator=gen, device=device, dtype=torch.int32
        )
        page_table = perm[: batch * width].view(batch, width).contiguous()
        q = (
            torch.randn((total_q, hq, head_dim), generator=gen, device=device) * 0.5
        ).to(torch.bfloat16)
        cu_seqlens_q = torch.tensor(
            [0, 8, 13, 14, 14, 22], dtype=torch.int32, device=device
        )
        cache_seqlens = torch.tensor(
            cache_seqlens_list, dtype=torch.int32, device=device
        )

        # Trees per request:
        #   req 0 (q=8): forks at depth 0, 1, 2 (unbalanced)
        #   req 1 (q=5): star tree (all children hang off root 0)
        #   req 2 (q=1): single-node root-only decode
        #   req 3 (q=0): empty request
        #   req 4 (q=8): deep-branching comb + fork at depth 2
        tree_masks = torch.cat(
            [
                _tree_mask_from_parents([0, 0, 1, 0, 1, 2, 3, 2]),
                _star_mask(5),
                _chain_mask(1),
                _tree_mask_from_parents([0, 0, 1, 2, 1, 4, 2, 6]),
            ]
        ).to(device)
        assert tree_masks.shape == (total_q,)

        out = torch.full(
            (total_q, hq, head_dim), float("nan"), dtype=torch.bfloat16, device=device
        )
        binding = paged_decode.bind(
            plan,
            scratch=_scratch_for(plan, device),
            q=q,
            k_cache=caches["k_cache"],
            v_cache=caches["v_cache"],
            output=out,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
            tree_mask=tree_masks,
            **caches["extra_bind"],
        )
        paged_decode.run(binding)

        ref = _paged_tree_attention_reference(
            q=q,
            k_cache_bf16=caches["k_ref"],
            v_cache_bf16=caches["v_ref"],
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
            tree_mask=tree_masks,
        )
        assert torch.isfinite(out).all()
        atol = 3e-2 if kv_dtype == "nvfp4_4o6k" else 2e-2
        torch.testing.assert_close(out.float(), ref.float(), rtol=2e-2, atol=atol)
    finally:
        session.close()


@pytest.mark.parametrize("kv_dtype", ["bfloat16", "float8_e4m3fn", "nvfp4_4o6k"])
@pytest.mark.parametrize("prefix_len", [0, 7, 13, 64, 513, 4097])
@pytest.mark.parametrize("topology", ["chain", "star", "random"])
def test_paged_decode_tree_mask_prefix_lengths_and_topologies(
    kv_dtype, prefix_len, topology
):
    """Verify exact tree masking across short/long prefixes and tree topologies."""
    require_b12x()
    device = torch.device("cuda")
    hq, hkv, head_dim, page_size = 32, 2, 128, 128
    batch, q_len = 2, 8
    total_q = batch * q_len
    kv_len = prefix_len + q_len

    caps = paged_decode.Caps(
        device=device,
        num_q_heads=hq,
        num_kv_heads=hkv,
        head_dim_qk=head_dim,
        head_dim_vo=head_dim,
        page_size=page_size,
        max_batch=batch,
        max_q_per_req=q_len,
        kv_dtype=kv_dtype,
        has_tree_mask=True,
    )
    plan, session = _prepare_plan(caps)
    try:
        width = (kv_len + page_size - 1) // page_size
        num_pages = batch * width + 2
        caches = _build_kv_caches(
            plan=plan,
            kv_dtype=kv_dtype,
            num_pages=num_pages,
            page_size=page_size,
            num_kv_heads=hkv,
            head_dim=head_dim,
            seed=101 + prefix_len,
            device=device,
        )
        gen = torch.Generator(device=device).manual_seed(202 + prefix_len)
        perm = torch.randperm(
            num_pages, generator=gen, device=device, dtype=torch.int32
        )
        page_table = perm[: batch * width].view(batch, width).contiguous()
        q = (
            torch.randn((total_q, hq, head_dim), generator=gen, device=device) * 0.5
        ).to(torch.bfloat16)
        cu_seqlens_q = torch.tensor(
            [0, q_len, 2 * q_len], dtype=torch.int32, device=device
        )
        cache_seqlens = torch.tensor([kv_len, kv_len], dtype=torch.int32, device=device)

        if topology == "chain":
            masks = [_chain_mask(q_len), _chain_mask(q_len)]
        elif topology == "star":
            masks = [_star_mask(q_len), _star_mask(q_len)]
        else:
            masks = [_random_tree_mask(q_len, 11), _random_tree_mask(q_len, 23)]
        tree_mask = torch.cat(masks).to(device)

        out = torch.full(
            (total_q, hq, head_dim), float("nan"), dtype=torch.bfloat16, device=device
        )
        binding = paged_decode.bind(
            plan,
            scratch=_scratch_for(plan, device),
            q=q,
            k_cache=caches["k_cache"],
            v_cache=caches["v_cache"],
            output=out,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
            tree_mask=tree_mask,
            **caches["extra_bind"],
        )
        paged_decode.run(binding)

        ref = _paged_tree_attention_reference(
            q=q,
            k_cache_bf16=caches["k_ref"],
            v_cache_bf16=caches["v_ref"],
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
            tree_mask=tree_mask,
        )
        assert torch.isfinite(out).all()
        atol = 3e-2 if kv_dtype == "nvfp4_4o6k" else 2e-2
        torch.testing.assert_close(out.float(), ref.float(), rtol=2e-2, atol=atol)
    finally:
        session.close()


@pytest.mark.parametrize("kv_dtype", ["bfloat16", "float8_e4m3fn", "nvfp4_4o6k"])
def test_paged_decode_tree_mask_chain_matches_non_tree(kv_dtype):
    """A causal chain tree_mask must match has_tree_mask=False."""
    require_b12x()
    device = torch.device("cuda")
    hq, hkv, head_dim, page_size = 32, 2, 128, 128
    batch, q_len = 2, 8
    total_q = batch * q_len
    seqlens = [130, 520]

    caps_plain = paged_decode.Caps(
        device=device,
        num_q_heads=hq,
        num_kv_heads=hkv,
        head_dim_qk=head_dim,
        head_dim_vo=head_dim,
        page_size=page_size,
        max_batch=batch,
        max_q_per_req=q_len,
        kv_dtype=kv_dtype,
        has_tree_mask=False,
    )
    caps_tree = paged_decode.Caps(
        device=device,
        num_q_heads=hq,
        num_kv_heads=hkv,
        head_dim_qk=head_dim,
        head_dim_vo=head_dim,
        page_size=page_size,
        max_batch=batch,
        max_q_per_req=q_len,
        kv_dtype=kv_dtype,
        has_tree_mask=True,
    )
    plan_plain, sess_plain = _prepare_plan(caps_plain)
    plan_tree, sess_tree = _prepare_plan(caps_tree)
    try:
        width = (max(seqlens) + page_size - 1) // page_size
        num_pages = batch * width + 2
        caches = _build_kv_caches(
            plan=plan_plain,
            kv_dtype=kv_dtype,
            num_pages=num_pages,
            page_size=page_size,
            num_kv_heads=hkv,
            head_dim=head_dim,
            seed=77,
            device=device,
        )
        gen = torch.Generator(device=device).manual_seed(88)
        perm = torch.randperm(
            num_pages, generator=gen, device=device, dtype=torch.int32
        )
        page_table = perm[: batch * width].view(batch, width).contiguous()
        q = (
            torch.randn((total_q, hq, head_dim), generator=gen, device=device) * 0.5
        ).to(torch.bfloat16)
        cu_seqlens_q = torch.tensor(
            [0, q_len, 2 * q_len], dtype=torch.int32, device=device
        )
        cache_seqlens = torch.tensor(seqlens, dtype=torch.int32, device=device)
        chain = torch.cat([_chain_mask(q_len), _chain_mask(q_len)]).to(device)

        out_plain = torch.empty(
            (total_q, hq, head_dim), dtype=torch.bfloat16, device=device
        )
        out_tree = torch.empty_like(out_plain)
        paged_decode.run(
            paged_decode.bind(
                plan_plain,
                scratch=_scratch_for(plan_plain, device),
                q=q,
                k_cache=caches["k_cache"],
                v_cache=caches["v_cache"],
                output=out_plain,
                page_table=page_table,
                cache_seqlens=cache_seqlens,
                cu_seqlens_q=cu_seqlens_q,
                **caches["extra_bind"],
            )
        )
        paged_decode.run(
            paged_decode.bind(
                plan_tree,
                scratch=_scratch_for(plan_tree, device),
                q=q,
                k_cache=caches["k_cache"],
                v_cache=caches["v_cache"],
                output=out_tree,
                page_table=page_table,
                cache_seqlens=cache_seqlens,
                cu_seqlens_q=cu_seqlens_q,
                tree_mask=chain,
                **caches["extra_bind"],
            )
        )
        torch.testing.assert_close(out_tree, out_plain, rtol=1e-2, atol=1e-2)
    finally:
        sess_plain.close()
        sess_tree.close()


def test_paged_decode_tree_mask_sliding_window():
    """Tree masking composes cleanly with sliding window attention."""
    require_b12x()
    device = torch.device("cuda")
    hq, hkv, head_dim, page_size = 32, 2, 128, 64
    window_left = 95
    q_lens = [8, 4, 1]
    cache_seqlens_list = [200, 12, 140]
    batch = len(q_lens)
    total_q = sum(q_lens)

    caps = paged_decode.Caps(
        device=device,
        num_q_heads=hq,
        num_kv_heads=hkv,
        head_dim_qk=head_dim,
        head_dim_vo=head_dim,
        page_size=page_size,
        max_batch=batch,
        max_q_per_req=8,
        kv_dtype="float8_e4m3fn",
        window_left=window_left,
        has_tree_mask=True,
    )
    plan, session = _prepare_plan(caps)
    try:
        width = (max(cache_seqlens_list) + page_size - 1) // page_size
        num_pages = batch * width + 2
        caches = _build_kv_caches(
            plan=plan,
            kv_dtype="float8_e4m3fn",
            num_pages=num_pages,
            page_size=page_size,
            num_kv_heads=hkv,
            head_dim=head_dim,
            seed=303,
            device=device,
        )
        gen = torch.Generator(device=device).manual_seed(404)
        perm = torch.randperm(
            num_pages, generator=gen, device=device, dtype=torch.int32
        )
        page_table = perm[: batch * width].view(batch, width).contiguous()
        q = (
            torch.randn((total_q, hq, head_dim), generator=gen, device=device) * 0.5
        ).to(torch.bfloat16)
        cu_seqlens_q = torch.tensor([0, 8, 12, 13], dtype=torch.int32, device=device)
        cache_seqlens = torch.tensor(
            cache_seqlens_list, dtype=torch.int32, device=device
        )
        tree_mask = torch.cat(
            [_random_tree_mask(8, 5), _star_mask(4), _chain_mask(1)]
        ).to(device)
        out = torch.empty((total_q, hq, head_dim), dtype=torch.bfloat16, device=device)
        paged_decode.run(
            paged_decode.bind(
                plan,
                scratch=_scratch_for(plan, device),
                q=q,
                k_cache=caches["k_cache"],
                v_cache=caches["v_cache"],
                output=out,
                page_table=page_table,
                cache_seqlens=cache_seqlens,
                cu_seqlens_q=cu_seqlens_q,
                tree_mask=tree_mask,
                **caches["extra_bind"],
            )
        )
        ref = _paged_tree_attention_reference(
            q=q,
            k_cache_bf16=caches["k_ref"],
            v_cache_bf16=caches["v_ref"],
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
            tree_mask=tree_mask,
            window_left=window_left,
        )
        torch.testing.assert_close(out.float(), ref.float(), rtol=2e-2, atol=2e-2)
    finally:
        session.close()


@pytest.mark.parametrize("kv_dtype", ["float8_e4m3fn", "nvfp4_4o6k"])
def test_paged_decode_tree_mask_cuda_graph_replay(kv_dtype):
    """Capture paged_decode with tree_mask in a CUDA graph and mutate inputs across replays."""
    require_b12x()
    device = torch.device("cuda")
    hq, hkv, head_dim, page_size = 32, 2, 128, 128
    max_batch, max_q = 4, 8
    max_total_q = max_batch * max_q

    caps = paged_decode.Caps(
        device=device,
        num_q_heads=hq,
        num_kv_heads=hkv,
        head_dim_qk=head_dim,
        head_dim_vo=head_dim,
        page_size=page_size,
        max_batch=max_batch,
        max_q_per_req=max_q,
        kv_dtype=kv_dtype,
        has_tree_mask=True,
    )
    plan, session = _prepare_plan(caps)
    try:
        width = 8
        num_pages = max_batch * width + 4
        caches = _build_kv_caches(
            plan=plan,
            kv_dtype=kv_dtype,
            num_pages=num_pages,
            page_size=page_size,
            num_kv_heads=hkv,
            head_dim=head_dim,
            seed=505,
            device=device,
        )
        gen = torch.Generator(device=device).manual_seed(606)
        perm = torch.randperm(
            num_pages, generator=gen, device=device, dtype=torch.int32
        )
        page_table = perm[: max_batch * width].view(max_batch, width).contiguous()

        q_buf = (
            torch.randn((max_total_q, hq, head_dim), generator=gen, device=device) * 0.5
        ).to(torch.bfloat16)
        out_buf = torch.zeros_like(q_buf)
        cu_buf = torch.tensor([0, 8, 16, 24, 32], dtype=torch.int32, device=device)
        seq_buf = torch.tensor([16, 130, 520, 900], dtype=torch.int32, device=device)
        tm_buf = torch.cat([_chain_mask(8) for _ in range(max_batch)]).to(device)
        scratch = _scratch_for(plan, device)

        binding = paged_decode.bind(
            plan,
            scratch=scratch,
            q=q_buf,
            k_cache=caches["k_cache"],
            v_cache=caches["v_cache"],
            output=out_buf,
            page_table=page_table,
            cache_seqlens=seq_buf,
            cu_seqlens_q=cu_buf,
            tree_mask=tm_buf,
            **caches["extra_bind"],
        )

        # Warmup and capture.
        paged_decode.run(binding)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            paged_decode.run(binding)

        # Replay 1: ragged q_lens = [8, 5, 0, 1] with star + branching trees.
        cu_buf.copy_(torch.tensor([0, 8, 13, 13, 14], dtype=torch.int32, device=device))
        seq_buf.copy_(
            torch.tensor([520, 20, 64, 900], dtype=torch.int32, device=device)
        )
        tm_buf.zero_()
        tm_buf[:14].copy_(
            torch.cat(
                [
                    _tree_mask_from_parents([0, 0, 1, 0, 1, 2, 3, 2]),
                    _star_mask(5),
                    _chain_mask(1),
                ]
            ).to(device)
        )
        graph.replay()
        torch.cuda.synchronize()

        ref1 = _paged_tree_attention_reference(
            q=q_buf[:14],
            k_cache_bf16=caches["k_ref"],
            v_cache_bf16=caches["v_ref"],
            page_table=page_table,
            cache_seqlens=seq_buf,
            cu_seqlens_q=cu_buf,
            tree_mask=tm_buf[:14],
        )
        atol = 3e-2 if kv_dtype == "nvfp4_4o6k" else 2e-2
        torch.testing.assert_close(
            out_buf[:14].float(), ref1.float(), rtol=2e-2, atol=atol
        )

        # Replay 2: different ragged split [1, 8, 6, 8] and new random trees.
        cu_buf.copy_(torch.tensor([0, 1, 9, 15, 23], dtype=torch.int32, device=device))
        seq_buf.copy_(
            torch.tensor([128, 700, 130, 8], dtype=torch.int32, device=device)
        )
        tm_buf.zero_()
        tm_buf[:23].copy_(
            torch.cat(
                [
                    _chain_mask(1),
                    _random_tree_mask(8, 31),
                    _random_tree_mask(6, 37),
                    _random_tree_mask(8, 41),
                ]
            ).to(device)
        )
        graph.replay()
        torch.cuda.synchronize()

        ref2 = _paged_tree_attention_reference(
            q=q_buf[:23],
            k_cache_bf16=caches["k_ref"],
            v_cache_bf16=caches["v_ref"],
            page_table=page_table,
            cache_seqlens=seq_buf,
            cu_seqlens_q=cu_buf,
            tree_mask=tm_buf[:23],
        )
        torch.testing.assert_close(
            out_buf[:23].float(), ref2.float(), rtol=2e-2, atol=atol
        )
    finally:
        session.close()


def test_paged_decode_tree_mask_contract_and_compile_keys():
    """Verify validation rules and compile-key separation for has_tree_mask."""
    assert paged_decode.supports(
        num_q_heads=32,
        num_kv_heads=2,
        head_dim_qk=128,
        head_dim_vo=128,
        page_size=128,
        kv_dtype="float8_e4m3fn",
        has_tree_mask=True,
    )
    assert paged_decode.supports(
        num_q_heads=32,
        num_kv_heads=2,
        head_dim_qk=128,
        head_dim_vo=128,
        page_size=128,
        kv_dtype="nvfp4_4o6k",
        has_tree_mask=True,
    )
    assert not paged_decode.supports(
        num_q_heads=32,
        num_kv_heads=2,
        head_dim_qk=128,
        head_dim_vo=128,
        page_size=128,
        kv_dtype="bfloat16",
        causal=False,
        has_tree_mask=True,
    )
    assert not paged_decode.supports(
        num_q_heads=32,
        num_kv_heads=2,
        head_dim_qk=128,
        head_dim_vo=128,
        page_size=128,
        kv_dtype="nvfp4_4o6k",
        msa_block_sparse=True,
        has_tree_mask=True,
    )

    q_plain = PagedDecodeQuery(
        kv_dtype="float8_e4m3fn",
        num_q_heads=32,
        num_kv_heads=2,
        head_dim_qk=128,
        head_dim_vo=128,
        page_size=128,
        max_batch=4,
        max_q_per_req=8,
        window_left=-1,
        causal=True,
        has_sinks=False,
        descale_layout="tensor",
        sm_count=188,
        has_tree_mask=False,
    )
    q_tree = PagedDecodeQuery(
        kv_dtype="float8_e4m3fn",
        num_q_heads=32,
        num_kv_heads=2,
        head_dim_qk=128,
        head_dim_vo=128,
        page_size=128,
        max_batch=4,
        max_q_per_req=8,
        window_left=-1,
        causal=True,
        has_sinks=False,
        descale_layout="tensor",
        sm_count=188,
        has_tree_mask=True,
    )
    cfg = default_config(q_plain)
    assert _compile_key(q_plain, cfg) != _compile_key(q_tree, cfg)

    require_b12x()
    device = torch.device("cuda")
    hq, hkv, head_dim, page_size = 16, 2, 128, 64
    plan_plain, sess_plain = _prepare_plan(
        paged_decode.Caps(
            device=device,
            num_q_heads=hq,
            num_kv_heads=hkv,
            head_dim_qk=head_dim,
            head_dim_vo=head_dim,
            page_size=page_size,
            max_batch=2,
            max_q_per_req=4,
            has_tree_mask=False,
        )
    )
    plan_tree, sess_tree = _prepare_plan(
        paged_decode.Caps(
            device=device,
            num_q_heads=hq,
            num_kv_heads=hkv,
            head_dim_qk=head_dim,
            head_dim_vo=head_dim,
            page_size=page_size,
            max_batch=2,
            max_q_per_req=4,
            has_tree_mask=True,
        )
    )
    try:
        q = torch.zeros((4, hq, head_dim), dtype=torch.bfloat16, device=device)
        out = torch.empty_like(q)
        k_cache = torch.zeros(
            (4, page_size, hkv, head_dim), dtype=torch.bfloat16, device=device
        )
        v_cache = torch.zeros_like(k_cache)
        page_table = torch.zeros((2, 2), dtype=torch.int32, device=device)
        cache_seqlens = torch.tensor([2, 2], dtype=torch.int32, device=device)
        cu_seqlens_q = torch.tensor([0, 2, 4], dtype=torch.int32, device=device)
        good_tm = torch.ones(4, dtype=torch.int32, device=device)

        common = dict(
            q=q,
            k_cache=k_cache,
            v_cache=v_cache,
            output=out,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
        )

        # has_tree_mask=False rejects non-None tree_mask.
        with pytest.raises(ValueError, match="without tree_mask"):
            paged_decode.bind(
                plan_plain,
                scratch=_scratch_for(plan_plain, device),
                tree_mask=good_tm,
                **common,
            )

        # has_tree_mask=True rejects None, wrong dtype, wrong rank, short length, non-contiguous, CPU.
        with pytest.raises(ValueError, match="requires tree_mask"):
            paged_decode.bind(
                plan_tree,
                scratch=_scratch_for(plan_tree, device),
                **common,
            )
        with pytest.raises(ValueError, match="torch.int32"):
            paged_decode.bind(
                plan_tree,
                scratch=_scratch_for(plan_tree, device),
                tree_mask=good_tm.long(),
                **common,
            )
        with pytest.raises(ValueError, match="rank 1"):
            paged_decode.bind(
                plan_tree,
                scratch=_scratch_for(plan_tree, device),
                tree_mask=good_tm.view(2, 2),
                **common,
            )
        with pytest.raises(ValueError, match="smaller than query rows"):
            paged_decode.bind(
                plan_tree,
                scratch=_scratch_for(plan_tree, device),
                tree_mask=good_tm[:3],
                **common,
            )
        with pytest.raises(ValueError, match="unit inner stride|contiguous"):
            paged_decode.bind(
                plan_tree,
                scratch=_scratch_for(plan_tree, device),
                tree_mask=torch.ones(8, dtype=torch.int32, device=device)[::2],
                **common,
            )
        with pytest.raises(ValueError, match="must be on"):
            paged_decode.bind(
                plan_tree,
                scratch=_scratch_for(plan_tree, device),
                tree_mask=good_tm.cpu(),
                **common,
            )
    finally:
        sess_plain.close()
        sess_tree.close()
