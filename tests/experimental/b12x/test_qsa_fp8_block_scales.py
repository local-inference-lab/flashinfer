"""GPU correctness, contract, and CUDA-graph tests for per-128 block-scaled FP8 QSA and 4-head DSA indexing.

Covers:
1. Bitwise parity of ``b12x.attention.qsa.write_fp8_block128_kv`` against the
   per-128 upward power-of-two FP8 E4M3FN reference, including zero blocks,
   power-of-two boundaries, extreme magnitudes, tiny subnormals, negative and
   out-of-range slots, strided source/cache views, and CUDA graph replay.
2. Numerical parity of sparse paged MQA/GQA (both split decode/verify and direct
   selected-position prefill, plus prepared ``meta``-tensor compilation) at
   ``q_heads in (4, 8, 16)``, ``kv_heads = 1``, ``head_dim = 256``, and
   ``selection_width = 2048`` across short, boundary, and long contexts for
   both per-128 block-scaled FP8 KV and BF16 KV caches.
3. Backward compatibility of scalar ``k_descale``/``v_descale`` FP8 caches and
   ``selection_width = 2051``, plus fail-closed validation on invalid scale
   contracts.
4. Numerical parity and CUDA-graph replay of ``b12x.attention.dsa_indexer`` at
   ``n_heads = 4``, ``head_dim = 128``, ``topk = 2048``, NoPE, ``norm_eps = 1e-6``,
   and weight scale ``128**-0.5 * 4**-0.5`` across decode, speculative
   verification (``rows = 4``), and prefill regimes.
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from b12x.attention import dsa_indexer
from b12x.attention.paged._selected_forward import (
    launch_selected_paged_gqa_direct,
    launch_sparse_gqa_merge,
    launch_sparse_gqa_split,
)
from b12x.attention.qsa import (
    compile_sparse_paged_gqa,
    launch_sparse_paged_gqa,
    split_row_limit,
    write_fp8_block128_kv,
)
from b12x.preparation import (
    PreparationSession,
    PreparedCall,
    compile_only_launches,
    load_programs,
)

requires_sm120 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 12,
    reason="requires SM120+ CUDA GPU",
)


def _ceil_pow2_f32(scale: torch.Tensor) -> torch.Tensor:
    """Apply IEEE-754 upward power-of-two rounding on non-negative FP32 values."""
    bits = scale.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    rounded = ((bits + 0x7FFFFF) & 0x7F800000).to(torch.int32).view(torch.float32)
    return torch.where(scale == scale, rounded, scale)


def _reference_quantize_fp8_block128(
    x: torch.Tensor, *, scale_floor: float = 0.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference per-128 upward power-of-two FP8 E4M3FN quantizer."""
    x_f32 = x.to(torch.float32)
    orig_shape = x_f32.shape
    head_dim = orig_shape[-1]
    grouped = x_f32.reshape(*orig_shape[:-1], head_dim // 128, 128)
    amax = torch.clamp(grouped.abs().amax(dim=-1), min=448.0 * float(scale_floor))
    scale = _ceil_pow2_f32(amax / 448.0)
    quant_scale = torch.where(scale == 0.0, torch.zeros_like(scale), 1.0 / scale)
    quant = torch.clamp(grouped * quant_scale.unsqueeze(-1), -448.0, 448.0).to(
        torch.float8_e4m3fn
    )
    return quant.reshape(orig_shape), scale


def _dequantize_fp8_block128(quant: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Dequantize per-128 block-scaled FP8 cache into FP32."""
    shape = quant.shape
    head_dim = shape[-1]
    grouped = quant.to(torch.float32).reshape(*shape[:-1], head_dim // 128, 128)
    return (grouped * scales.unsqueeze(-1)).reshape(shape)


def _reference_sparse_mqa(
    *,
    query: torch.Tensor,
    k_deq: torch.Tensor,
    v_deq: torch.Tensor,
    block_table: torch.Tensor,
    request_ids: torch.Tensor,
    selected_positions: torch.Tensor,
    query_positions: torch.Tensor,
    softmax_scale: float,
    output_gate: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference causal sparse paged MQA/GQA over dequantized K/V."""
    rows, q_heads, head_dim = query.shape
    page_size = int(k_deq.shape[1])
    kv_heads = int(k_deq.shape[2])
    heads_per_kv = q_heads // kv_heads
    head_to_kv = torch.arange(q_heads, device=query.device) // heads_per_kv
    out = torch.zeros_like(query)
    lse = torch.full(
        (rows, q_heads), float("-inf"), dtype=torch.float32, device=query.device
    )
    table_batch, table_width = map(int, block_table.shape)
    num_pages = int(k_deq.shape[0])
    for row in range(rows):
        req = int(request_ids[row].item())
        if req < 0 or req >= table_batch:
            continue
        qpos = int(query_positions[row].item())
        pos = selected_positions[row].to(torch.int64)
        pos = pos[(pos >= 0) & (pos <= qpos)]
        if pos.numel() == 0:
            continue
        log_pages = torch.div(pos, page_size, rounding_mode="floor")
        in_table = log_pages < table_width
        pos = pos[in_table]
        log_pages = log_pages[in_table]
        if pos.numel() == 0:
            continue
        phys_pages = block_table[req, log_pages].to(torch.int64)
        valid_pages = (phys_pages >= 0) & (phys_pages < num_pages)
        pos = pos[valid_pages]
        phys_pages = phys_pages[valid_pages]
        if pos.numel() == 0:
            continue
        page_off = torch.remainder(pos, page_size)
        gathered_k = k_deq[phys_pages, page_off][:, head_to_kv].float()
        gathered_v = v_deq[phys_pages, page_off][:, head_to_kv].float()
        logits = torch.einsum("hd,khd->hk", query[row].float(), gathered_k) * float(
            softmax_scale
        )
        lse[row] = torch.logsumexp(logits, dim=-1)
        probs = torch.softmax(logits, dim=-1)
        out_row = torch.einsum("hk,khd->hd", probs, gathered_v).to(torch.bfloat16)
        if output_gate is not None:
            gate = torch.sigmoid(output_gate[row].float()).to(torch.bfloat16)
            out_row = (out_row.float() * gate.unsqueeze(-1).float()).to(torch.bfloat16)
        out[row] = out_row
    return out, lse


def _reference_indexer_quantize_q_and_weights(
    q_bf16: torch.Tensor,
    raw_weights: torch.Tensor,
    *,
    weights_scale: float,
    amax_floor: float = 1e-10,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference UE8M0 FP8 query quantizer and folded head weights."""
    q_f32 = q_bf16.to(torch.float32)
    amax = torch.clamp(q_f32.abs().amax(dim=-1), min=float(amax_floor))
    q_scale = _ceil_pow2_f32(amax / 448.0)
    quant_scale = torch.where(q_scale == 0.0, torch.zeros_like(q_scale), 1.0 / q_scale)
    q_fp8 = torch.clamp(q_f32 * quant_scale.unsqueeze(-1), -448.0, 448.0).to(
        torch.float8_e4m3fn
    )
    w_out = raw_weights.to(torch.float32) * q_scale * float(weights_scale)
    return q_fp8, w_out


def _reference_indexer_pack_normed_k_cache(
    k_raw_bf16: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    *,
    eps: float = 1e-6,
    page_size: int = 64,
    amax_floor: float = 1e-10,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference LayerNorm(128) + BF16 round + UE8M0 FP8 paged indexer K cache."""
    k_f32 = k_raw_bf16.to(torch.float32)
    mean = k_f32.mean(dim=-1, keepdim=True)
    var = (k_f32 - mean).square().mean(dim=-1, keepdim=True)
    normed = (k_f32 - mean) * torch.rsqrt(
        var + float(eps)
    ) * weight.float() + bias.float()
    normed = normed.to(torch.bfloat16).to(torch.float32)

    amax = torch.clamp(normed.abs().amax(dim=-1), min=float(amax_floor))
    k_scale = _ceil_pow2_f32(amax / 448.0)
    quant_scale = torch.where(k_scale == 0.0, torch.zeros_like(k_scale), 1.0 / k_scale)
    k_fp8 = torch.clamp(normed * quant_scale.unsqueeze(-1), -448.0, 448.0).to(
        torch.float8_e4m3fn
    )

    num_tokens, head_dim = k_fp8.shape
    num_pages = math.ceil(num_tokens / page_size)
    padded_tokens = num_pages * page_size
    cache = torch.zeros(
        (num_pages, page_size * (head_dim + 4)),
        dtype=torch.uint8,
        device=k_raw_bf16.device,
    )
    k_pad = torch.zeros(
        (padded_tokens, head_dim), dtype=torch.uint8, device=k_raw_bf16.device
    )
    k_pad[:num_tokens].copy_(k_fp8.view(torch.uint8))
    s_pad = torch.zeros((padded_tokens,), dtype=torch.float32, device=k_raw_bf16.device)
    s_pad[:num_tokens].copy_(k_scale)
    data_bytes = page_size * head_dim
    cache[:, :data_bytes].copy_(k_pad.view(num_pages, data_bytes))
    cache[:, data_bytes:].copy_(s_pad.view(torch.uint8).view(num_pages, page_size * 4))
    return cache, k_fp8, k_scale


def _reference_indexer_scores(
    q_fp8: torch.Tensor,
    weights_scaled: torch.Tensor,
    k_fp8: torch.Tensor,
    k_scale: torch.Tensor,
    page_table: torch.Tensor,
    seqlens: torch.Tensor,
    *,
    page_size: int = 64,
) -> torch.Tensor:
    """Reference paged DSA indexer logits matching ReLU(Q @ K^T) * w * k_scale."""
    rows = int(q_fp8.shape[0])
    width_tokens = int(page_table.shape[1]) * page_size
    num_pages = k_fp8.shape[0] // page_size
    k_pages = k_fp8.to(torch.float32).view(num_pages, page_size, -1)
    s_pages = k_scale.view(num_pages, page_size)
    pos = torch.arange(width_tokens, device=q_fp8.device, dtype=torch.long)
    pcol = torch.div(pos, page_size, rounding_mode="floor")
    poff = pos % page_size
    out = torch.full(
        (rows, width_tokens), float("-inf"), dtype=torch.float32, device=q_fp8.device
    )
    for r in range(rows):
        length = int(seqlens[r].item())
        if length <= 0:
            continue
        p_ids = page_table[r, pcol[:length]].to(torch.long)
        k_sel = k_pages[p_ids, poff[:length]]
        s_sel = s_pages[p_ids, poff[:length]]
        dots = torch.matmul(q_fp8[r].to(torch.float32), k_sel.transpose(0, 1))
        logits = (F.relu(dots) * weights_scaled[r].unsqueeze(1)).sum(dim=0) * s_sel
        out[r, :length] = logits
    return out


def _build_selected_positions(
    *,
    rows: int,
    seq_len: int,
    selection_width: int,
    device: torch.device,
    seed: int,
    include_inactive: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    request_ids = torch.zeros((rows,), dtype=torch.int32, device=device)
    query_positions = torch.empty((rows,), dtype=torch.int64, device=device)
    selected = torch.full((rows, selection_width), -1, dtype=torch.int32, device=device)
    for r in range(rows):
        if include_inactive and rows >= 4 and r == rows - 1:
            request_ids[r] = -1
            query_positions[r] = -1
            continue
        qpos = seq_len - 1 - (r % min(seq_len, 64))
        query_positions[r] = qpos
        available = qpos + 1
        if available <= selection_width:
            perm = torch.randperm(available, generator=g, dtype=torch.int32)
            selected[r, :available] = perm.to(device)
            # Add a couple of future positions past qpos when space permits to verify causal masking.
            if available + 2 <= selection_width and qpos + 2 < seq_len:
                selected[r, available] = qpos + 1
                selected[r, available + 1] = qpos + 2
        else:
            perm = torch.randperm(available, generator=g, dtype=torch.int32)[
                :selection_width
            ]
            selected[r] = perm.to(device)
    return request_ids, query_positions, selected


def _populate_kv_caches(
    *,
    seq_len: int,
    kv_heads: int,
    head_dim: int,
    page_size: int,
    kv_mode: str,
    device: torch.device,
    seed: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    logical_pages = math.ceil(seq_len / page_size)
    num_pages = logical_pages + 3
    perm_pages = torch.randperm(num_pages, generator=g, dtype=torch.int32)[
        :logical_pages
    ]
    block_table = perm_pages.unsqueeze(0).to(device).contiguous()

    k_raw = torch.randn(
        (seq_len, kv_heads, head_dim), generator=g, dtype=torch.bfloat16
    )
    v_raw = torch.randn(
        (seq_len, kv_heads, head_dim), generator=g, dtype=torch.bfloat16
    )
    # Give the two 128-element halves distinct dynamic ranges so wrong half scales fail loudly.
    k_raw[..., :128] *= 0.25
    k_raw[..., 128:] *= 4.0
    v_raw[..., :128] *= 2.5
    v_raw[..., 128:] *= 0.125
    if seq_len >= 4:
        k_raw[0, :, :128] = 0.0
        v_raw[1, :, 128:] = 0.0
    k_raw = k_raw.to(device)
    v_raw = v_raw.to(device)

    positions = torch.arange(seq_len, device=device, dtype=torch.int64)
    slots = block_table[0, torch.div(positions, page_size, rounding_mode="floor")].to(
        torch.int64
    ) * page_size + torch.remainder(positions, page_size)

    if kv_mode == "bf16":
        k_cache = torch.zeros(
            (num_pages, page_size, kv_heads, head_dim),
            dtype=torch.bfloat16,
            device=device,
        )
        v_cache = torch.zeros_like(k_cache)
        phys = block_table[
            0, torch.div(positions, page_size, rounding_mode="floor")
        ].long()
        off = torch.remainder(positions, page_size).long()
        k_cache[phys, off] = k_raw
        v_cache[phys, off] = v_raw
        return (
            k_cache,
            v_cache,
            None,
            None,
            k_cache.float(),
            v_cache.float(),
            block_table,
        )

    assert kv_mode == "fp8_block128"
    k_cache = torch.zeros(
        (num_pages, page_size, kv_heads, head_dim),
        dtype=torch.float8_e4m3fn,
        device=device,
    )
    v_cache = torch.zeros_like(k_cache)
    k_scales = torch.zeros(
        (num_pages, page_size, kv_heads, head_dim // 128),
        dtype=torch.float32,
        device=device,
    )
    v_scales = torch.zeros_like(k_scales)
    write_fp8_block128_kv(k_raw, v_raw, k_cache, v_cache, k_scales, v_scales, slots)
    k_deq = _dequantize_fp8_block128(k_cache, k_scales)
    v_deq = _dequantize_fp8_block128(v_cache, v_scales)
    return k_cache, v_cache, k_scales, v_scales, k_deq, v_deq, block_table


@requires_sm120
@pytest.mark.parametrize("kv_heads", [1, 2])
@pytest.mark.parametrize("page_size", [16, 64])
@pytest.mark.parametrize("slot_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("scale_floor", [0.0, 1e-6])
def test_write_fp8_block128_kv_bit_exact_parity(
    kv_heads: int,
    page_size: int,
    slot_dtype: torch.dtype,
    scale_floor: float,
) -> None:
    """Writer matches the per-128 power-of-two FP8 reference bit-for-bit."""
    device = torch.device("cuda")
    torch.manual_seed(20260401)
    tokens, head_dim, num_pages = 37, 256, 4

    # Pack K and V inside a wider fused QKV allocation to verify non-contiguous row strides.
    qkv = torch.randn(
        tokens, (4 + 2 * kv_heads) * head_dim, device=device, dtype=torch.bfloat16
    )
    key = qkv[:, 4 * head_dim : (4 + kv_heads) * head_dim].view(
        tokens, kv_heads, head_dim
    )
    value = qkv[:, (4 + kv_heads) * head_dim :].view(tokens, kv_heads, head_dim)
    assert not key.is_contiguous() and key.stride(-1) == 1

    # Inject edge cases: zero half-blocks, full-zero rows, exact pow2 boundaries, large & tiny values.
    key[0, :, :128] = 0.0
    key[0, :, 128:] = 448.0 * 4.0  # exact power-of-two scale = 4.0
    key[1, :, :128] = 448.0 * 4.0 + 4.0  # rounds up to 8.0
    key[1, :, 128:] = 0.0
    key[2] = 0.0
    value[2] = 0.0
    key[3, :, :128] = 1e-35
    key[3, :, 128:] = -1e20
    value[3, :, :128] = 3.0e37
    value[3, :, 128:] = -1e-38
    key[4, :, :128] = -0.0

    # Strided outer page view simulating a 2-layer interleaved pool.
    k_pool = torch.full(
        (num_pages, 2, page_size, kv_heads, head_dim),
        0x5A,
        dtype=torch.uint8,
        device=device,
    )
    v_pool = torch.full_like(k_pool, 0xA5)
    ks_pool = torch.full(
        (num_pages, 2, page_size, kv_heads, head_dim // 128),
        -7.0,
        dtype=torch.float32,
        device=device,
    )
    vs_pool = torch.full_like(ks_pool, -9.0)

    k_cache = k_pool[:, 1].view(torch.float8_e4m3fn)
    v_cache = v_pool[:, 1].view(torch.float8_e4m3fn)
    k_scales = ks_pool[:, 1]
    v_scales = vs_pool[:, 1]

    perm = torch.randperm(num_pages * page_size, device=device)[:tokens].to(slot_dtype)
    perm[5] = -1
    perm[6] = num_pages * page_size  # out-of-range sentinel
    perm[7] = num_pages * page_size + 19

    write_fp8_block128_kv(
        key, value, k_cache, v_cache, k_scales, v_scales, perm, scale_floor=scale_floor
    )
    torch.cuda.synchronize()

    # Sibling layer slice must remain untouched.
    assert torch.all(k_pool[:, 0] == 0x5A)
    assert torch.all(v_pool[:, 0] == 0xA5)
    assert torch.all(ks_pool[:, 0] == -7.0)
    assert torch.all(vs_pool[:, 0] == -9.0)

    ref_kq, ref_ks = _reference_quantize_fp8_block128(key, scale_floor=scale_floor)
    ref_vq, ref_vs = _reference_quantize_fp8_block128(value, scale_floor=scale_floor)

    written_slots: set[int] = set()
    for t in range(tokens):
        s = int(perm[t].item())
        if s < 0 or s >= num_pages * page_size:
            continue
        written_slots.add(s)
        p, off = divmod(s, page_size)
        assert torch.equal(
            k_cache[p, off].view(torch.uint8), ref_kq[t].view(torch.uint8)
        ), f"K FP8 mismatch at token {t}"
        assert torch.equal(
            v_cache[p, off].view(torch.uint8), ref_vq[t].view(torch.uint8)
        ), f"V FP8 mismatch at token {t}"
        assert torch.equal(
            k_scales[p, off].view(torch.int32), ref_ks[t].view(torch.int32)
        ), f"K scale bit mismatch at token {t}"
        assert torch.equal(
            v_scales[p, off].view(torch.int32), ref_vs[t].view(torch.int32)
        ), f"V scale bit mismatch at token {t}"

    # Verify unwritten slots retain sentinel values.
    for s in range(num_pages * page_size):
        if s in written_slots:
            continue
        p, off = divmod(s, page_size)
        assert torch.all(k_cache[p, off].view(torch.uint8) == 0x5A)
        assert torch.all(v_cache[p, off].view(torch.uint8) == 0xA5)
        assert torch.all(k_scales[p, off] == -7.0)
        assert torch.all(v_scales[p, off] == -9.0)


@requires_sm120
def test_write_fp8_block128_kv_cuda_graph_and_zero_tokens() -> None:
    device = torch.device("cuda")
    torch.manual_seed(77)
    pages, page_size, kv_heads, head_dim = 4, 64, 1, 256
    kc = torch.zeros(
        pages, page_size, kv_heads, head_dim, dtype=torch.float8_e4m3fn, device=device
    )
    vc = torch.zeros_like(kc)
    ks = torch.zeros(pages, page_size, kv_heads, 2, dtype=torch.float32, device=device)
    vs = torch.zeros_like(ks)

    # Zero-token call must be a clean no-op.
    write_fp8_block128_kv(
        torch.empty(0, kv_heads, head_dim, dtype=torch.bfloat16, device=device),
        torch.empty(0, kv_heads, head_dim, dtype=torch.bfloat16, device=device),
        kc,
        vc,
        ks,
        vs,
        torch.empty(0, dtype=torch.int64, device=device),
    )

    key = torch.randn(8, kv_heads, head_dim, dtype=torch.bfloat16, device=device)
    value = torch.randn(8, kv_heads, head_dim, dtype=torch.bfloat16, device=device)
    slots = torch.tensor(
        [0, 1, 64, 65, 128, -1, 255, 256], dtype=torch.int64, device=device
    )

    # Warmup before capture.
    write_fp8_block128_kv(key, value, kc, vc, ks, vs, slots)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        write_fp8_block128_kv(key, value, kc, vc, ks, vs, slots)

    for step in range(3):
        key.normal_(mean=float(step), std=float(step + 1))
        value.normal_(mean=-float(step), std=float(step + 2))
        slots.copy_(
            torch.tensor(
                [
                    3 + step,
                    67 + step,
                    131 + step,
                    195 + step,
                    -1,
                    10 + step,
                    74 + step,
                    999,
                ],
                dtype=torch.int64,
                device=device,
            )
        )
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated() == before
        ref_kq, ref_ks = _reference_quantize_fp8_block128(key)
        ref_vq, ref_vs = _reference_quantize_fp8_block128(value)
        for t in range(8):
            s = int(slots[t].item())
            if s < 0 or s >= pages * page_size:
                continue
            p, off = divmod(s, page_size)
            assert torch.equal(
                kc[p, off].view(torch.uint8), ref_kq[t].view(torch.uint8)
            )
            assert torch.equal(
                vc[p, off].view(torch.uint8), ref_vq[t].view(torch.uint8)
            )
            assert torch.equal(
                ks[p, off].view(torch.int32), ref_ks[t].view(torch.int32)
            )
            assert torch.equal(
                vs[p, off].view(torch.int32), ref_vs[t].view(torch.int32)
            )


@requires_sm120
def test_write_fp8_block128_kv_validation_fails_closed() -> None:
    device = torch.device("cuda")
    k = torch.randn(4, 1, 256, dtype=torch.bfloat16, device=device)
    v = torch.randn_like(k)
    kc = torch.zeros(2, 64, 1, 256, dtype=torch.float8_e4m3fn, device=device)
    vc = torch.zeros_like(kc)
    ks = torch.zeros(2, 64, 1, 2, dtype=torch.float32, device=device)
    vs = torch.zeros_like(ks)
    slots = torch.arange(4, dtype=torch.int64, device=device)

    with pytest.raises(ValueError, match="scale_floor"):
        write_fp8_block128_kv(k, v, kc, vc, ks, vs, slots, scale_floor=-1.0)
    with pytest.raises(ValueError, match="scale_floor"):
        write_fp8_block128_kv(k, v, kc, vc, ks, vs, slots, scale_floor=float("nan"))
    with pytest.raises(ValueError, match="multiple of 128"):
        write_fp8_block128_kv(
            torch.randn(4, 1, 192, dtype=torch.bfloat16, device=device),
            torch.randn(4, 1, 192, dtype=torch.bfloat16, device=device),
            torch.zeros(2, 64, 1, 192, dtype=torch.float8_e4m3fn, device=device),
            torch.zeros(2, 64, 1, 192, dtype=torch.float8_e4m3fn, device=device),
            ks,
            vs,
            slots,
        )
    with pytest.raises(TypeError, match="float32"):
        write_fp8_block128_kv(k, v, kc, vc, ks.to(torch.bfloat16), vs, slots)
    with pytest.raises(TypeError, match="float8_e4m3fn"):
        write_fp8_block128_kv(k, v, kc.to(torch.bfloat16), vc, ks, vs, slots)
    with pytest.raises(TypeError, match="int32 or int64"):
        write_fp8_block128_kv(k, v, kc, vc, ks, vs, slots.to(torch.int16))
    with pytest.raises(ValueError, match="shape"):
        write_fp8_block128_kv(
            k,
            v,
            kc,
            vc,
            torch.zeros(2, 64, 1, 4, dtype=torch.float32, device=device),
            vs,
            slots,
        )


@requires_sm120
@pytest.mark.parametrize("direct_kv_warps", [1, 2, 4])
@pytest.mark.parametrize("with_gate", [False, True])
def test_sparse_mqa_fp8_block128_asymmetric_halves(
    direct_kv_warps: int, with_gate: bool
) -> None:
    """Verify both 128-element halves apply independent K and V block scales across split and direct paths."""
    device = torch.device("cuda")
    torch.manual_seed(909 + direct_kv_warps)
    q_heads, kv_heads, head_dim, page_size = 16, 1, 256, 64
    seq_len, selection_width = 512, 2048
    pages = seq_len // page_size + 2

    k_raw = torch.randn(
        seq_len, kv_heads, head_dim, dtype=torch.bfloat16, device=device
    )
    v_raw = torch.randn(
        seq_len, kv_heads, head_dim, dtype=torch.bfloat16, device=device
    )
    # Force 256x scale separation between the two 128-dim halves in opposite directions for K and V.
    k_raw[..., :128] *= 0.0625
    k_raw[..., 128:] *= 16.0
    v_raw[..., :128] *= 16.0
    v_raw[..., 128:] *= 0.0625

    k_cache = torch.zeros(
        pages, page_size, kv_heads, head_dim, dtype=torch.float8_e4m3fn, device=device
    )
    v_cache = torch.zeros_like(k_cache)
    k_scales = torch.zeros(
        pages, page_size, kv_heads, 2, dtype=torch.float32, device=device
    )
    v_scales = torch.zeros_like(k_scales)
    slots = torch.arange(seq_len, dtype=torch.int64, device=device)
    write_fp8_block128_kv(k_raw, v_raw, k_cache, v_cache, k_scales, v_scales, slots)
    k_deq = _dequantize_fp8_block128(k_cache, k_scales)
    v_deq = _dequantize_fp8_block128(v_cache, v_scales)

    block_table = torch.arange(
        seq_len // page_size, dtype=torch.int32, device=device
    ).unsqueeze(0)
    rows = 4
    q = torch.randn(rows, q_heads, head_dim, dtype=torch.bfloat16, device=device) * 0.1
    gate = (
        torch.randn(rows, q_heads, dtype=torch.bfloat16, device=device)
        if with_gate
        else None
    )
    req_ids, qpos, selected = _build_selected_positions(
        rows=rows,
        seq_len=seq_len,
        selection_width=selection_width,
        device=device,
        seed=42,
    )
    ref_out, ref_lse = _reference_sparse_mqa(
        query=q,
        k_deq=k_deq,
        v_deq=v_deq,
        block_table=block_table,
        request_ids=req_ids,
        selected_positions=selected,
        query_positions=qpos,
        softmax_scale=head_dim**-0.5,
        output_gate=gate,
    )

    # Direct selected-position kernel for every kv_warps in (1, 2, 4).
    out_direct = torch.empty_like(q)
    lse_direct = torch.empty((rows, q_heads), dtype=torch.float32, device=device)
    launch_selected_paged_gqa_direct(
        query=q,
        key_cache=k_cache,
        value_cache=v_cache,
        k_descale=None,
        v_descale=None,
        block_table=block_table,
        request_ids=req_ids,
        selected_positions=selected,
        query_positions=qpos,
        output=out_direct,
        output_lse=lse_direct,
        output_gate=gate,
        softmax_scale=head_dim**-0.5,
        kv_warps=direct_kv_warps,
        key_scales=k_scales,
        value_scales=v_scales,
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(out_direct, ref_out, rtol=0.02, atol=0.02)
    torch.testing.assert_close(lse_direct, ref_lse, rtol=1e-3, atol=1e-3)

    # Split + merge kernel across split counts (once per with_gate).
    if direct_kv_warps == 2:
        for splits in (1, 16, 32, 64):
            partial = torch.empty(
                rows, splits, q_heads, head_dim, dtype=torch.float32, device=device
            )
            plse = torch.empty(
                rows, splits, q_heads, dtype=torch.float32, device=device
            )
            out_split = torch.empty_like(q)
            lse_split = torch.empty((rows, q_heads), dtype=torch.float32, device=device)
            launch_sparse_gqa_split(
                query=q,
                key_cache=k_cache,
                value_cache=v_cache,
                k_descale=None,
                v_descale=None,
                block_table=block_table,
                request_ids=req_ids,
                selected_positions=selected,
                query_positions=qpos,
                partial_output=partial,
                partial_lse=plse,
                softmax_scale=head_dim**-0.5,
                splits=splits,
                key_scales=k_scales,
                value_scales=v_scales,
            )
            launch_sparse_gqa_merge(
                partial_output=partial,
                partial_lse=plse,
                output=out_split,
                output_lse=lse_split,
                output_gate=gate,
                rows=rows,
                splits=splits,
            )
            torch.cuda.synchronize()
            torch.testing.assert_close(out_split, ref_out, rtol=0.02, atol=0.02)
            torch.testing.assert_close(lse_split, ref_lse, rtol=1e-3, atol=1e-3)


@requires_sm120
@pytest.mark.parametrize("kv_mode", ["fp8_block128", "bf16"])
@pytest.mark.parametrize("q_heads", [4, 8, 16])
@pytest.mark.parametrize(
    ("seq_len", "rows", "splits"),
    [
        (128, 1, 64),
        (1024, 1, 64),
        (2048, 1, 64),
        (4096, 1, 64),
        (16384, 1, 64),
        (4096, 4, 32),
        (16384, 4, 32),
        (1024, 136, 1),
        (2048, 136, 1),
        (4096, 144, 1),
        (16384, 144, 1),
    ],
)
def test_sparse_mqa_matrix_fp8_block128_and_bf16(
    kv_mode: str,
    q_heads: int,
    seq_len: int,
    rows: int,
    splits: int,
) -> None:
    """Parity across TP head counts, contexts, decode/spec-verify/prefill, and FP8 block-128 vs BF16 KV."""
    device = torch.device("cuda")
    kv_heads, head_dim, page_size, selection_width = 1, 256, 64, 2048
    seed = 1000 + q_heads * 31 + seq_len + rows

    k_cache, v_cache, k_scales, v_scales, k_deq, v_deq, block_table = (
        _populate_kv_caches(
            seq_len=seq_len,
            kv_heads=kv_heads,
            head_dim=head_dim,
            page_size=page_size,
            kv_mode=kv_mode,
            device=device,
            seed=seed,
        )
    )
    g = torch.Generator(device="cpu").manual_seed(seed + 7)
    q = (
        torch.randn((rows, q_heads, head_dim), generator=g, dtype=torch.bfloat16) * 0.2
    ).to(device)
    req_ids, qpos, selected = _build_selected_positions(
        rows=rows,
        seq_len=seq_len,
        selection_width=selection_width,
        device=device,
        seed=seed + 13,
        include_inactive=rows >= 4,
    )
    out = torch.full_like(q, float("nan"))
    direct = rows > split_row_limit(kv_heads)
    assert direct == (splits == 1)
    partial = (
        None
        if direct
        else torch.empty(
            rows, splits, q_heads, head_dim, dtype=torch.float32, device=device
        )
    )
    plse = (
        None
        if direct
        else torch.empty(rows, splits, q_heads, dtype=torch.float32, device=device)
    )

    launch_sparse_paged_gqa(
        query=q,
        key_cache=k_cache,
        value_cache=v_cache,
        block_table=block_table,
        request_ids=req_ids,
        selected_positions=selected,
        query_positions=qpos,
        output=out,
        partial_output=partial,
        partial_lse=plse,
        softmax_scale=head_dim**-0.5,
        block_n=16,
        splits=splits,
        direct_kv_warps=2,
        key_scales=k_scales,
        value_scales=v_scales,
    )
    torch.cuda.synchronize()
    assert torch.isfinite(out).all()

    # Check a representative subset of rows on large prefill batches to keep test runtime bounded.
    check_rows = (
        list(range(rows))
        if rows <= 8
        else sorted({0, 1, 2, rows // 2, rows - 2, rows - 1})
    )
    idx = torch.tensor(check_rows, dtype=torch.long, device=device)
    ref_out, _ = _reference_sparse_mqa(
        query=q[idx],
        k_deq=k_deq,
        v_deq=v_deq,
        block_table=block_table,
        request_ids=req_ids[idx],
        selected_positions=selected[idx],
        query_positions=qpos[idx],
        softmax_scale=head_dim**-0.5,
    )
    torch.testing.assert_close(out[idx], ref_out, rtol=0.02, atol=0.015)
    if rows >= 4:
        assert not out[-1].any()


@requires_sm120
def test_sparse_mqa_fp8_block128_prepared_meta_compile_and_launch() -> None:
    """``compile_sparse_paged_gqa`` on meta tensors and ``_prepared`` launch match reference for split and direct."""
    device = torch.device("cuda")
    q_heads, kv_heads, head_dim, page_size, selection_width = 16, 1, 256, 64, 2048
    seq_len = 2560
    k_cache, v_cache, k_scales, v_scales, k_deq, v_deq, block_table = (
        _populate_kv_caches(
            seq_len=seq_len,
            kv_heads=kv_heads,
            head_dim=head_dim,
            page_size=page_size,
            kv_mode="fp8_block128",
            device=device,
            seed=555,
        )
    )
    assert k_scales is not None and v_scales is not None

    for rows, splits in ((4, 32), (140, 1)):
        q = (
            torch.randn(rows, q_heads, head_dim, dtype=torch.bfloat16, device=device)
            * 0.2
        )
        req_ids, qpos, selected = _build_selected_positions(
            rows=rows,
            seq_len=seq_len,
            selection_width=selection_width,
            device=device,
            seed=556 + rows,
        )
        # Compile from meta tensors mirroring PreparedSelectedAttention.
        meta = lambda t: torch.empty_strided(
            t.shape, t.stride(), dtype=t.dtype, device="meta"
        )
        with compile_only_launches():
            programs = compile_sparse_paged_gqa(
                query=meta(q),
                key_cache=meta(k_cache),
                value_cache=meta(v_cache),
                request_ids=meta(req_ids),
                selected_positions=meta(selected),
                direct_kv_warps=2,
                key_scales=meta(k_scales),
                value_scales=meta(v_scales),
            )
        load_programs(programs)
        out = torch.empty_like(q)
        partial = (
            torch.empty(
                rows, splits, q_heads, head_dim, dtype=torch.float32, device=device
            )
            if splits > 1
            else None
        )
        plse = (
            torch.empty(rows, splits, q_heads, dtype=torch.float32, device=device)
            if splits > 1
            else None
        )
        launch_sparse_paged_gqa(
            query=q,
            key_cache=k_cache,
            value_cache=v_cache,
            block_table=block_table,
            request_ids=req_ids,
            selected_positions=selected,
            query_positions=qpos,
            output=out,
            partial_output=partial,
            partial_lse=plse,
            softmax_scale=head_dim**-0.5,
            block_n=16,
            splits=splits,
            direct_kv_warps=2,
            key_scales=k_scales,
            value_scales=v_scales,
            _prepared=programs,
        )
        torch.cuda.synchronize()
        check = torch.tensor([0, rows // 2, rows - 1], dtype=torch.long, device=device)
        ref_out, _ = _reference_sparse_mqa(
            query=q[check],
            k_deq=k_deq,
            v_deq=v_deq,
            block_table=block_table,
            request_ids=req_ids[check],
            selected_positions=selected[check],
            query_positions=qpos[check],
            softmax_scale=head_dim**-0.5,
        )
        torch.testing.assert_close(out[check], ref_out, rtol=0.02, atol=0.015)


@requires_sm120
@pytest.mark.parametrize(("rows", "splits"), [(4, 32), (136, 1)])
def test_sparse_mqa_fp8_block128_cuda_graph_capture_and_replay(
    rows: int, splits: int
) -> None:
    """Capture KV write + sparse MQA forward in a CUDA graph and verify zero-alloc replay across mutated inputs."""
    device = torch.device("cuda")
    torch.manual_seed(808 + rows)
    q_heads, kv_heads, head_dim, page_size, selection_width = 16, 1, 256, 64, 2048
    seq_len = 2560
    k_cache, v_cache, k_scales, v_scales, _, _, block_table = _populate_kv_caches(
        seq_len=seq_len,
        kv_heads=kv_heads,
        head_dim=head_dim,
        page_size=page_size,
        kv_mode="fp8_block128",
        device=device,
        seed=808,
    )
    assert k_scales is not None and v_scales is not None

    q = torch.randn(rows, q_heads, head_dim, dtype=torch.bfloat16, device=device) * 0.2
    new_k = torch.randn(rows, kv_heads, head_dim, dtype=torch.bfloat16, device=device)
    new_v = torch.randn(rows, kv_heads, head_dim, dtype=torch.bfloat16, device=device)
    # Write incoming tokens into the spare trailing page slots.
    spare_page = int(k_cache.shape[0]) - 1
    write_slots = (
        torch.arange(rows, dtype=torch.int64, device=device) % page_size
        + spare_page * page_size
    )
    req_ids, qpos, selected = _build_selected_positions(
        rows=rows,
        seq_len=seq_len,
        selection_width=selection_width,
        device=device,
        seed=809,
    )
    out = torch.empty_like(q)
    partial = (
        torch.empty(rows, splits, q_heads, head_dim, dtype=torch.float32, device=device)
        if splits > 1
        else None
    )
    plse = (
        torch.empty(rows, splits, q_heads, dtype=torch.float32, device=device)
        if splits > 1
        else None
    )

    def run_step() -> None:
        write_fp8_block128_kv(
            new_k, new_v, k_cache, v_cache, k_scales, v_scales, write_slots
        )
        launch_sparse_paged_gqa(
            query=q,
            key_cache=k_cache,
            value_cache=v_cache,
            block_table=block_table,
            request_ids=req_ids,
            selected_positions=selected,
            query_positions=qpos,
            output=out,
            partial_output=partial,
            partial_lse=plse,
            softmax_scale=head_dim**-0.5,
            block_n=16,
            splits=splits,
            direct_kv_warps=2,
            key_scales=k_scales,
            value_scales=v_scales,
        )

    run_step()
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run_step()

    for step in range(2):
        q.normal_(std=0.25)
        new_k.normal_(std=2.0 + step)
        new_v.normal_(std=3.0 + step)
        _, new_qpos, new_sel = _build_selected_positions(
            rows=rows,
            seq_len=seq_len,
            selection_width=selection_width,
            device=device,
            seed=900 + step,
        )
        qpos.copy_(new_qpos)
        selected.copy_(new_sel)
        out.fill_(float("nan"))
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated() == before
        k_deq = _dequantize_fp8_block128(k_cache, k_scales)
        v_deq = _dequantize_fp8_block128(v_cache, v_scales)
        check = torch.tensor([0, rows - 1], dtype=torch.long, device=device)
        ref_out, _ = _reference_sparse_mqa(
            query=q[check],
            k_deq=k_deq,
            v_deq=v_deq,
            block_table=block_table,
            request_ids=req_ids[check],
            selected_positions=selected[check],
            query_positions=qpos[check],
            softmax_scale=head_dim**-0.5,
        )
        torch.testing.assert_close(out[check], ref_out, rtol=0.02, atol=0.015)


@requires_sm120
def test_sparse_mqa_backward_compat_and_fail_closed_validation() -> None:
    """Scalar FP8 descale and selection_width=2051 keep working; invalid contracts fail closed."""
    device = torch.device("cuda")
    torch.manual_seed(303)
    rows, q_heads, kv_heads, head_dim, page_size = 4, 8, 1, 256, 64
    k_cache = torch.randn(4, page_size, kv_heads, head_dim, device=device).to(
        torch.float8_e4m3fn
    )
    v_cache = torch.randn(4, page_size, kv_heads, head_dim, device=device).to(
        torch.float8_e4m3fn
    )
    k_scales = torch.ones(4, page_size, kv_heads, 2, dtype=torch.float32, device=device)
    v_scales = torch.ones_like(k_scales)
    k_descale = torch.tensor([0.5], dtype=torch.float32, device=device)
    v_descale = torch.tensor([2.0], dtype=torch.float32, device=device)
    block_table = torch.arange(4, dtype=torch.int32, device=device).unsqueeze(0)
    req_ids = torch.zeros(rows, dtype=torch.int32, device=device)
    qpos = torch.full((rows,), 127, dtype=torch.int64, device=device)
    q = torch.randn(rows, q_heads, head_dim, dtype=torch.bfloat16, device=device) * 0.2
    out = torch.empty_like(q)
    partial = torch.empty(
        rows, 16, q_heads, head_dim, dtype=torch.float32, device=device
    )
    plse = torch.empty(rows, 16, q_heads, dtype=torch.float32, device=device)

    # Scalar FP8 descale works at both 2048 and 2051.
    for width in (2048, 2051):
        sel = torch.full((rows, width), -1, dtype=torch.int32, device=device)
        sel[:, :128] = torch.arange(128, dtype=torch.int32, device=device)
        launch_sparse_paged_gqa(
            query=q,
            key_cache=k_cache,
            value_cache=v_cache,
            k_descale=k_descale,
            v_descale=v_descale,
            block_table=block_table,
            request_ids=req_ids,
            selected_positions=sel,
            query_positions=qpos,
            output=out,
            partial_output=partial,
            partial_lse=plse,
            softmax_scale=head_dim**-0.5,
            block_n=16,
            splits=16,
        )
        torch.cuda.synchronize()
        ref_out, _ = _reference_sparse_mqa(
            query=q,
            k_deq=k_cache.float() * k_descale,
            v_deq=v_cache.float() * v_descale,
            block_table=block_table,
            request_ids=req_ids,
            selected_positions=sel,
            query_positions=qpos,
            softmax_scale=head_dim**-0.5,
        )
        torch.testing.assert_close(out, ref_out, rtol=0.02, atol=0.01)

    sel_2048 = torch.full((rows, 2048), -1, dtype=torch.int32, device=device)
    sel_2048[:, :128] = torch.arange(128, dtype=torch.int32, device=device)

    # Mutual exclusivity: block scales + scalar descale must fail closed.
    with pytest.raises(ValueError, match="not per-tensor|mutually exclusive"):
        launch_sparse_paged_gqa(
            query=q,
            key_cache=k_cache,
            value_cache=v_cache,
            k_descale=k_descale,
            v_descale=v_descale,
            key_scales=k_scales,
            value_scales=v_scales,
            block_table=block_table,
            request_ids=req_ids,
            selected_positions=sel_2048,
            query_positions=qpos,
            output=out,
            partial_output=partial,
            partial_lse=plse,
            softmax_scale=head_dim**-0.5,
            block_n=16,
            splits=16,
        )

    # Missing value_scales must fail closed.
    with pytest.raises(ValueError, match="key_scales and value_scales"):
        launch_sparse_paged_gqa(
            query=q,
            key_cache=k_cache,
            value_cache=v_cache,
            key_scales=k_scales,
            value_scales=None,
            block_table=block_table,
            request_ids=req_ids,
            selected_positions=sel_2048,
            query_positions=qpos,
            output=out,
            partial_output=partial,
            partial_lse=plse,
            softmax_scale=head_dim**-0.5,
            block_n=16,
            splits=16,
        )

    # BF16 cache + block scales must fail closed.
    with pytest.raises(ValueError, match="block key_scales/value_scales"):
        launch_sparse_paged_gqa(
            query=q,
            key_cache=k_cache.to(torch.bfloat16),
            value_cache=v_cache.to(torch.bfloat16),
            key_scales=k_scales,
            value_scales=v_scales,
            block_table=block_table,
            request_ids=req_ids,
            selected_positions=sel_2048,
            query_positions=qpos,
            output=out,
            partial_output=partial,
            partial_lse=plse,
            softmax_scale=head_dim**-0.5,
            block_n=16,
            splits=16,
        )

    # Wrong scale dtype for FP8 block-128 must fail closed.
    with pytest.raises(TypeError, match="float32"):
        launch_sparse_paged_gqa(
            query=q,
            key_cache=k_cache,
            value_cache=v_cache,
            key_scales=k_scales.to(torch.bfloat16),
            value_scales=v_scales.to(torch.bfloat16),
            block_table=block_table,
            request_ids=req_ids,
            selected_positions=sel_2048,
            query_positions=qpos,
            output=out,
            partial_output=partial,
            partial_lse=plse,
            softmax_scale=head_dim**-0.5,
            block_n=16,
            splits=16,
        )

    # Wrong scale shape (e.g., NVFP4's head_dim // 16 = 16 instead of 2) must fail closed.
    with pytest.raises(ValueError, match="shape"):
        launch_sparse_paged_gqa(
            query=q,
            key_cache=k_cache,
            value_cache=v_cache,
            key_scales=torch.ones(
                4, page_size, kv_heads, 16, dtype=torch.float32, device=device
            ),
            value_scales=torch.ones(
                4, page_size, kv_heads, 16, dtype=torch.float32, device=device
            ),
            block_table=block_table,
            request_ids=req_ids,
            selected_positions=sel_2048,
            query_positions=qpos,
            output=out,
            partial_output=partial,
            partial_lse=plse,
            softmax_scale=head_dim**-0.5,
            block_n=16,
            splits=16,
        )

    # Selection width below 2048 must fail closed.
    sel_small = torch.full((rows, 2047), -1, dtype=torch.int32, device=device)
    with pytest.raises(NotImplementedError, match="no CuTe implementation"):
        launch_sparse_paged_gqa(
            query=q,
            key_cache=k_cache,
            value_cache=v_cache,
            key_scales=k_scales,
            value_scales=v_scales,
            block_table=block_table,
            request_ids=req_ids,
            selected_positions=sel_small,
            query_positions=qpos,
            output=out,
            partial_output=partial,
            partial_lse=plse,
            softmax_scale=head_dim**-0.5,
            block_n=16,
            splits=16,
        )


def _prepare_and_bind_dsa(
    *,
    mode: str,
    rows: int,
    width_pages: int,
    q_fp8: torch.Tensor,
    weights: torch.Tensor,
    cache: torch.Tensor,
    page_table: torch.Tensor,
    seqlens: torch.Tensor,
    active_width: torch.Tensor | None,
    out_indices: torch.Tensor,
    out_scores: torch.Tensor | None,
    name: str,
) -> dsa_indexer.Binding:
    device = q_fp8.device
    caps = dsa_indexer.Caps(
        device=device,
        num_q_heads=4,
        max_q_rows=rows,
        max_page_table_width=width_pages,
        topk=2048,
        mode=mode,
    )
    inv = dsa_indexer.invocation_from_tensors(
        caps,
        q_fp8=q_fp8,
        query_weights=weights,
        index_k_cache=cache,
        page_table=page_table,
        cache_lengths=seqlens,
        active_width=active_width,
        output_indices=out_indices,
        output_scores=out_scores,
    )
    plan = dsa_indexer.plan(caps, invocation=inv)

    def make_call(state):
        specs = state.layout.scratch_specs()
        sc = torch.empty(specs[0].shape, dtype=specs[0].dtype, device=device)
        rt = state.bind(
            scratch=sc,
            real_page_table=page_table,
            cache_seqlens_int32=seqlens,
            active_width=active_width,
            expected_num_q_heads=4,
            shared_page_table=(mode == "prefill"),
            output_physical_slots=False,
        )
        return PreparedCall(
            run=lambda: state.run(
                rt,
                q_fp8=q_fp8,
                query_weights=weights,
                index_k_cache=cache,
                output_indices=out_indices,
                output_scores=out_scores,
            )
        )

    with PreparationSession(
        device=device, autotune=False, compile_workers=1
    ) as session:
        session.prepare((plan.request(name=name, prepare_call=make_call),))
        session.freeze()

    specs = dsa_indexer.scratch_specs(plan, device=device)
    scratch = torch.empty(specs[0].shape, dtype=specs[0].dtype, device=device)
    return dsa_indexer.bind(
        plan,
        scratch=scratch,
        q_fp8=q_fp8,
        query_weights=weights,
        index_k_cache=cache,
        page_table=page_table,
        cache_lengths=seqlens,
        active_width=active_width,
        output_indices=out_indices,
        output_scores=out_scores,
    )


@requires_sm120
@pytest.mark.parametrize(
    ("mode", "rows", "width_pages", "live_len", "with_active", "with_scores"),
    [
        ("decode", 1, 64, 128, True, True),
        ("decode", 1, 64, 1024, True, True),
        ("decode", 1, 64, 2048, True, True),
        ("decode", 1, 64, 4083, True, True),
        ("decode", 1, 256, 16384, True, True),
        ("decode", 4, 64, 4083, True, True),
        ("decode", 4, 256, 16384, False, False),
        ("decode", 16, 64, 4083, True, True),
        ("prefill", 64, 64, 4096, True, True),
        ("prefill", 256, 64, 4096, True, True),
        ("prefill", 512, 256, 16384, True, True),
        ("prefill", 1024, 64, 4096, False, False),
    ],
)
def test_dsa_indexer_4head_topk2048_parity(
    mode: str,
    rows: int,
    width_pages: int,
    live_len: int,
    with_active: bool,
    with_scores: bool,
) -> None:
    """Verify DSA Lightning Indexer at n_heads=4, head_dim=128, topk=2048, NoPE against reference."""
    device = torch.device("cuda")
    torch.manual_seed(4200 + rows + live_len)
    n_heads, head_dim, topk, page_size = 4, 128, 2048, 64
    weights_scale = (head_dim**-0.5) * (n_heads**-0.5)

    q_raw = (
        torch.randn(rows, n_heads, head_dim, dtype=torch.bfloat16, device=device) * 0.5
    )
    raw_weights = torch.randn(rows, n_heads, dtype=torch.bfloat16, device=device) * 0.5
    q_fp8, weights = _reference_indexer_quantize_q_and_weights(
        q_raw, raw_weights, weights_scale=weights_scale, amax_floor=1e-10
    )

    num_pages = width_pages + 3
    k_raw = (
        torch.randn(
            num_pages * page_size, head_dim, dtype=torch.bfloat16, device=device
        )
        * 0.5
    )
    ln_w = torch.randn(head_dim, dtype=torch.bfloat16, device=device) * 0.2 + 1.0
    ln_b = torch.randn(head_dim, dtype=torch.bfloat16, device=device) * 0.1
    cache, k_fp8, k_scale = _reference_indexer_pack_normed_k_cache(
        k_raw, ln_w, ln_b, eps=1e-6, page_size=page_size, amax_floor=1e-10
    )

    perm = torch.randperm(num_pages, dtype=torch.int32, device=device)[:width_pages]
    if mode == "prefill":
        page_table = perm.unsqueeze(0).expand(rows, -1)
        seqlens = torch.arange(1, rows + 1, dtype=torch.int32, device=device) + (
            live_len - rows
        )
    else:
        page_table = perm.unsqueeze(0).expand(rows, -1).contiguous()
        seqlens = torch.full((rows,), live_len, dtype=torch.int32, device=device)
        if rows == 4 and live_len >= 4:
            # Mirror speculative verification where each row sees one more token.
            seqlens = torch.arange(
                live_len - 3, live_len + 1, dtype=torch.int32, device=device
            )

    active = (
        torch.tensor([live_len], dtype=torch.int32, device=device)
        if with_active
        else None
    )
    out_indices = torch.full((rows, topk), -77, dtype=torch.int32, device=device)
    out_scores = (
        torch.full((rows, topk), float("nan"), dtype=torch.float32, device=device)
        if with_scores
        else None
    )

    binding = _prepare_and_bind_dsa(
        mode=mode,
        rows=rows,
        width_pages=width_pages,
        q_fp8=q_fp8,
        weights=weights,
        cache=cache,
        page_table=page_table,
        seqlens=seqlens,
        active_width=active,
        out_indices=out_indices,
        out_scores=out_scores,
        name=f"dsa_4h_{mode}_{rows}_{width_pages}_{live_len}_{int(with_active)}",
    )
    dsa_indexer.run(binding)
    torch.cuda.synchronize()

    check_rows = sorted({0, min(1, rows - 1), rows // 2, rows - 1})
    idx = torch.tensor(check_rows, dtype=torch.long, device=device)
    ref_logits = _reference_indexer_scores(
        q_fp8[idx],
        weights[idx],
        k_fp8,
        k_scale,
        page_table[idx].contiguous(),
        seqlens[idx],
        page_size=page_size,
    )
    for local_i, r in enumerate(check_rows):
        length = int(seqlens[r].item())
        expected_k = min(topk, length)
        got_row = out_indices[r]
        valid_mask = got_row >= 0
        got_valid = got_row[valid_mask]
        assert int(got_valid.numel()) == expected_k
        assert torch.all(got_row[~valid_mask] == -1)
        assert len(set(got_valid.tolist())) == expected_k

        ref_row = ref_logits[local_i, :length]
        got_ref_scores = ref_row[got_valid.long()]
        if out_scores is not None:
            torch.testing.assert_close(
                out_scores[r][valid_mask], got_ref_scores, rtol=1e-4, atol=1e-4
            )
        ref_top = torch.topk(ref_row, expected_k)
        kth_threshold = float(ref_top.values.min().item())
        assert float(got_ref_scores.min().item()) >= kth_threshold - 1e-4
        strictly_above = set(
            torch.nonzero(ref_row > kth_threshold + 1e-4, as_tuple=False)
            .flatten()
            .tolist()
        )
        got_set = set(got_valid.tolist())
        assert strictly_above <= got_set, (
            f"row {r} missed {len(strictly_above - got_set)} tokens strictly above kth threshold"
        )
        torch.testing.assert_close(
            torch.sort(got_ref_scores, descending=True).values,
            ref_top.values,
            rtol=1e-4,
            atol=1e-4,
        )


@requires_sm120
@pytest.mark.parametrize(
    ("mode", "rows"), [("decode", 1), ("decode", 4), ("prefill", 64)]
)
def test_dsa_indexer_4head_topk2048_cuda_graph_replay(mode: str, rows: int) -> None:
    """Capture 4-head topk=2048 DSA indexer in a CUDA graph and verify zero-alloc mutated replays."""
    device = torch.device("cuda")
    torch.manual_seed(6100 + rows)
    n_heads, head_dim, topk, page_size, width_pages = 4, 128, 2048, 64, 64
    weights_scale = (head_dim**-0.5) * (n_heads**-0.5)

    q_raw = (
        torch.randn(rows, n_heads, head_dim, dtype=torch.bfloat16, device=device) * 0.5
    )
    raw_weights = torch.randn(rows, n_heads, dtype=torch.bfloat16, device=device) * 0.5
    q_fp8, weights = _reference_indexer_quantize_q_and_weights(
        q_raw, raw_weights, weights_scale=weights_scale
    )

    num_pages = width_pages + 2
    k_raw = (
        torch.randn(
            num_pages * page_size, head_dim, dtype=torch.bfloat16, device=device
        )
        * 0.5
    )
    ln_w = torch.ones(head_dim, dtype=torch.bfloat16, device=device)
    ln_b = torch.zeros(head_dim, dtype=torch.bfloat16, device=device)
    cache, k_fp8, k_scale = _reference_indexer_pack_normed_k_cache(
        k_raw, ln_w, ln_b, eps=1e-6, page_size=page_size
    )

    base_pages = torch.arange(width_pages, dtype=torch.int32, device=device)
    page_table = (
        base_pages.unsqueeze(0).expand(rows, -1)
        if mode == "prefill"
        else base_pages.unsqueeze(0).expand(rows, -1).contiguous()
    )
    seqlens = torch.full((rows,), 3000, dtype=torch.int32, device=device)
    active = torch.tensor([3000], dtype=torch.int32, device=device)
    out_indices = torch.empty((rows, topk), dtype=torch.int32, device=device)
    out_scores = torch.empty((rows, topk), dtype=torch.float32, device=device)

    binding = _prepare_and_bind_dsa(
        mode=mode,
        rows=rows,
        width_pages=width_pages,
        q_fp8=q_fp8,
        weights=weights,
        cache=cache,
        page_table=page_table,
        seqlens=seqlens,
        active_width=active,
        out_indices=out_indices,
        out_scores=out_scores,
        name=f"dsa_4h_graph_{mode}_{rows}",
    )

    # Warmup before capture.
    dsa_indexer.run(binding)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        dsa_indexer.run(binding)

    for step, live_len in enumerate((1500, 3500)):
        q_raw.normal_(std=0.5)
        raw_weights.normal_(std=0.5)
        new_q_fp8, new_w = _reference_indexer_quantize_q_and_weights(
            q_raw, raw_weights, weights_scale=weights_scale
        )
        q_fp8.copy_(new_q_fp8)
        weights.copy_(new_w)
        if mode == "prefill":
            seqlens.copy_(
                torch.arange(1, rows + 1, dtype=torch.int32, device=device)
                + (live_len - rows)
            )
        else:
            seqlens.fill_(live_len)
        active.fill_(live_len)
        out_indices.fill_(-99)
        out_scores.fill_(float("nan"))
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated() == before

        check_rows = sorted({0, rows - 1})
        idx = torch.tensor(check_rows, dtype=torch.long, device=device)
        ref_logits = _reference_indexer_scores(
            q_fp8[idx],
            weights[idx],
            k_fp8,
            k_scale,
            page_table[idx].contiguous(),
            seqlens[idx],
            page_size=page_size,
        )
        for local_i, r in enumerate(check_rows):
            length = int(seqlens[r].item())
            exp_k = min(topk, length)
            got = out_indices[r]
            valid = got >= 0
            assert int(valid.sum().item()) == exp_k
            got_valid = got[valid]
            ref_row = ref_logits[local_i, :length]
            got_ref_scores = ref_row[got_valid.long()]
            torch.testing.assert_close(
                out_scores[r][valid],
                got_ref_scores,
                rtol=1e-4,
                atol=1e-4,
            )
            ref_top = torch.topk(ref_row, exp_k)
            kth_threshold = float(ref_top.values.min().item())
            assert float(got_ref_scores.min().item()) >= kth_threshold - 1e-4
            strictly_above = set(
                torch.nonzero(ref_row > kth_threshold + 1e-4, as_tuple=False)
                .flatten()
                .tolist()
            )
            assert strictly_above <= set(got_valid.tolist())
            torch.testing.assert_close(
                torch.sort(got_ref_scores, descending=True).values,
                ref_top.values,
                rtol=1e-4,
                atol=1e-4,
            )


def test_cpu_qsa_contract_and_tuning_error_messages_report_min_selection_width():
    """Verify QSA contract and tuning error strings report selection_width>=2048."""
    from b12x.attention.qsa._contract import Caps as QsaCaps
    from b12x.attention.qsa._tuning import QsaQuery, _validate_query
    from b12x.preparation import FrozenMapping

    with pytest.raises(NotImplementedError, match="selection_width>=2048"):
        QsaCaps(
            device=torch.device("cuda", 0),
            q_heads=16,
            kv_heads=2,
            head_dim=256,
            index_heads=4,
            index_kv_heads=1,
            index_head_dim=128,
            index_rotary_dim=128,
            main_page_size=16,
            compressed_page_size=8,
            max_batch=1,
            max_raw_state_slots=1,
            max_q_rows=1,
            max_seq_len=4096,
            num_main_cache_pages=16,
            num_compressed_cache_pages=4,
            max_speculative_tokens=1,
            compress_ratio=2,
            budget=1024,
        )

    bad_query = QsaQuery(
        q_dtype="bfloat16",
        kv_dtype="bfloat16",
        q_heads=16,
        kv_heads=2,
        head_dim=256,
        index_heads=4,
        index_kv_heads=1,
        index_head_dim=128,
        index_rotary_dim=128,
        main_page_size=16,
        compressed_page_size=8,
        max_batch=1,
        max_raw_state_slots=1,
        max_q_rows=1,
        max_seq_len=4096,
        num_main_cache_pages=16,
        num_compressed_cache_pages=4,
        max_speculative_tokens=1,
        compress_ratio=2,
        budget=1024,
        position_axes=1,
        mrope_interleaved=False,
        mrope_sections=None,
        rms_norm_eps=1e-6,
        abi=FrozenMapping(),
    )
    with pytest.raises(ValueError, match="selection_width>=2048"):
        _validate_query(bad_query, None)


def test_cpu_write_fp8_block128_kv_scale_floor_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Validate scale_floor bounds unconditionally (eager and under torch.compile)."""
    k = torch.empty(2, 1, 256, dtype=torch.bfloat16, device="cpu")
    v = torch.empty_like(k)
    kc = torch.empty(1, 16, 1, 256, dtype=torch.float8_e4m3fn, device="cpu")
    vc = torch.empty_like(kc)
    ks = torch.empty(1, 16, 1, 2, dtype=torch.float32, device="cpu")
    vs = torch.empty_like(ks)
    slots = torch.zeros(2, dtype=torch.int64, device="cpu")

    fp32_max = float(torch.finfo(torch.float32).max)
    max_valid_floor = math.nextafter(fp32_max / 448.0, 0.0)
    assert 448.0 * max_valid_floor <= fp32_max
    overflow_floor = fp32_max / 448.0 * (1.0 + 1e-6)
    assert 448.0 * overflow_floor > fp32_max

    invalid_floors = (-1.0, float("nan"), float("inf"), overflow_floor, 1e36)
    for bad in invalid_floors:
        with pytest.raises(ValueError, match="scale_floor"):
            write_fp8_block128_kv(k, v, kc, vc, ks, vs, slots, scale_floor=bad)

    # Boundary valid floor must pass scale_floor validation and reach the CUDA check.
    with pytest.raises(ValueError, match="requires CUDA tensors"):
        write_fp8_block128_kv(k, v, kc, vc, ks, vs, slots, scale_floor=max_valid_floor)

    # Validation must not be skipped when torch.compiler.is_compiling() is True.
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    for bad in invalid_floors:
        with pytest.raises(ValueError, match="scale_floor"):
            write_fp8_block128_kv(k, v, kc, vc, ks, vs, slots, scale_floor=bad)

    monkeypatch.undo()

    # Exercise actual torch.compile tracing to confirm scale_floor still fails closed.
    for bad in (-1.0, float("nan"), float("inf"), overflow_floor):

        @torch.compile(backend="eager", fullgraph=True)
        def _compiled(
            k_: torch.Tensor,
            v_: torch.Tensor,
            kc_: torch.Tensor,
            vc_: torch.Tensor,
            ks_: torch.Tensor,
            vs_: torch.Tensor,
            slots_: torch.Tensor,
            floor: float = bad,
        ) -> None:
            write_fp8_block128_kv(k_, v_, kc_, vc_, ks_, vs_, slots_, scale_floor=floor)

        with pytest.raises(
            (ValueError, torch._dynamo.exc.Unsupported), match="scale_floor"
        ):
            _compiled(k, v, kc, vc, ks, vs, slots)


def test_cpu_ceil_pow2_f32_preserves_nan_and_inf() -> None:
    """Reference upward pow2 rounding preserves NaN payloads and +inf without wrap-around."""
    vals = torch.tensor(
        [0.0, -0.0, 1.0, 1.5, float("inf"), float("nan")], dtype=torch.float32
    )
    out = _ceil_pow2_f32(vals)
    assert out[0].item() == 0.0
    assert out[1].item() == 0.0
    assert out[2].item() == 1.0
    assert out[3].item() == 2.0
    assert math.isinf(out[4].item()) and out[4].item() > 0.0
    assert math.isnan(out[5].item())

    # High-payload NaN that overflows bit 31 under (bits + 0x7FFFFF) & 0x7F800000.
    payload_nan = torch.tensor([0x7FC00000, 0x7FFFFFFF], dtype=torch.int32).view(
        torch.float32
    )
    assert torch.isnan(_ceil_pow2_f32(payload_nan)).all()


@requires_sm120
def test_write_fp8_block128_kv_nan_preserves_scale() -> None:
    """NaN inputs propagate NaN into stored FP8 payloads and block scales instead of +0.0."""
    device = torch.device("cuda")
    k = torch.ones(2, 1, 256, dtype=torch.bfloat16, device=device)
    v = torch.ones_like(k)
    # Token 0: partial-NaN in first K half and second V half.
    k[0, 0, 7] = float("nan")
    v[0, 0, 135] = float("nan")
    # Token 1: all-NaN in second K half and first V half.
    k[1, 0, 128:] = float("nan")
    v[1, 0, :128] = float("nan")

    kc = torch.zeros(1, 16, 1, 256, dtype=torch.float8_e4m3fn, device=device)
    vc = torch.zeros_like(kc)
    ks = torch.zeros(1, 16, 1, 2, dtype=torch.float32, device=device)
    vs = torch.zeros_like(ks)
    slots = torch.tensor([0, 1], dtype=torch.int64, device=device)

    write_fp8_block128_kv(k, v, kc, vc, ks, vs, slots, scale_floor=1e-6)
    torch.cuda.synchronize()

    assert torch.isnan(ks[0, 0, 0, 0])
    assert torch.isfinite(ks[0, 0, 0, 1]) and ks[0, 0, 0, 1].item() > 0.0
    assert torch.isfinite(vs[0, 0, 0, 0]) and vs[0, 0, 0, 0].item() > 0.0
    assert torch.isnan(vs[0, 0, 0, 1])
    assert torch.isnan(ks[0, 1, 0, 1])
    assert torch.isnan(vs[0, 1, 0, 0])
    assert torch.isnan(kc[0, 0, 0, :128].float()).all()
    assert torch.isnan(vc[0, 0, 0, 128:].float()).all()


def test_cpu_selected_forward_cache_key_reuses_block_scale_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Passing resolved block_scale_mode to _cache_key avoids re-running validation."""
    from b12x.attention.paged import _selected_forward as sf

    q = torch.empty(1, 4, 256, dtype=torch.bfloat16, device="meta")
    kc = torch.empty(2, 16, 1, 256, dtype=torch.float8_e4m3fn, device="meta")
    vc = torch.empty_like(kc)
    ks = torch.empty(2, 16, 1, 2, dtype=torch.float32, device="meta")
    vs = torch.empty_like(ks)
    req_ids = torch.empty(1, dtype=torch.int32, device="meta")
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    expected_none = sf._cache_key(
        q, kc, vc, req_ids, direct_output=False, return_lse=True, kv_warps=2
    )
    expected_fp8 = sf._cache_key(
        q,
        kc,
        vc,
        req_ids,
        direct_output=False,
        return_lse=True,
        kv_warps=2,
        key_scales=ks,
        value_scales=vs,
    )

    def _forbid(*args, **kwargs):
        raise AssertionError("_resolve_block_scale_mode should not be called again")

    monkeypatch.setattr(sf, "_resolve_block_scale_mode", _forbid)
    assert (
        sf._cache_key(
            q,
            kc,
            vc,
            req_ids,
            direct_output=False,
            return_lse=True,
            kv_warps=2,
            block_scale_mode=None,
        )
        == expected_none
    )
    assert (
        sf._cache_key(
            q,
            kc,
            vc,
            req_ids,
            direct_output=False,
            return_lse=True,
            kv_warps=2,
            key_scales=ks,
            value_scales=vs,
            block_scale_mode="fp8_block128",
        )
        == expected_fp8
    )


def test_cpu_selected_forward_fp8_block128_cache_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Direct fp8_block128 without LSE enables the FP8 Tensor Core kernel when requested."""
    from b12x.attention.paged import _selected_forward as sf
    from b12x.attention.paged._controls import FP8_DIRECT_KV_WARPS, paged_controls

    q = torch.empty(128, 16, 256, dtype=torch.bfloat16, device="meta")
    kc = torch.empty(2, 64, 1, 256, dtype=torch.float8_e4m3fn, device="meta")
    vc = torch.empty_like(kc)
    ks = torch.empty(2, 64, 1, 2, dtype=torch.float32, device="meta")
    vs = torch.empty_like(ks)
    vs_strided = torch.empty_strided(
        (2, 64, 1, 2), (64 * 4, 4, 4, 1), dtype=torch.float32, device="meta"
    )
    kc_nv4 = torch.empty(2, 64, 1, 128, dtype=torch.uint8, device="meta")
    ks_nv4 = torch.empty(2, 64, 1, 16, dtype=torch.uint8, device="meta")
    req_ids = torch.empty(128, dtype=torch.int32, device="meta")
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    k_fp8_w2 = sf._cache_key(
        q,
        kc,
        vc,
        req_ids,
        direct_output=True,
        return_lse=False,
        kv_warps=2,
        selected_forward_fp8=True,
        key_scales=ks,
        value_scales=vs,
    )
    k_fp8_w4 = sf._cache_key(
        q,
        kc,
        vc,
        req_ids,
        direct_output=True,
        return_lse=False,
        kv_warps=4,
        selected_forward_fp8=True,
        key_scales=ks,
        value_scales=vs,
    )
    k_bf16 = sf._cache_key(
        q,
        kc,
        vc,
        req_ids,
        direct_output=True,
        return_lse=False,
        kv_warps=2,
        selected_forward_fp8=False,
        key_scales=ks,
        value_scales=vs,
    )
    k_lse = sf._cache_key(
        q,
        kc,
        vc,
        req_ids,
        direct_output=True,
        return_lse=True,
        kv_warps=2,
        selected_forward_fp8=True,
        key_scales=ks,
        value_scales=vs,
    )
    k_split = sf._cache_key(
        q,
        kc,
        vc,
        req_ids,
        direct_output=False,
        return_lse=True,
        kv_warps=2,
        selected_forward_fp8=True,
        key_scales=ks,
        value_scales=vs,
    )
    k_diff_strides = sf._cache_key(
        q,
        kc,
        vc,
        req_ids,
        direct_output=True,
        return_lse=False,
        kv_warps=2,
        selected_forward_fp8=True,
        key_scales=ks,
        value_scales=vs_strided,
    )
    k_nv4 = sf._cache_key(
        q,
        kc_nv4,
        kc_nv4,
        req_ids,
        direct_output=True,
        return_lse=False,
        kv_warps=2,
        selected_forward_fp8=True,
        key_scales=ks_nv4,
        value_scales=ks_nv4,
    )

    assert k_fp8_w2[16] is True
    assert k_fp8_w2[10] == FP8_DIRECT_KV_WARPS
    assert k_fp8_w2 == k_fp8_w4
    assert k_fp8_w2[17:] == (ks.stride()[:3], vs.stride()[:3])
    assert k_bf16[16] is False
    assert k_lse[16] is False
    assert k_split[16] is False
    assert k_diff_strides[16] is True
    assert k_diff_strides != k_fp8_w2
    assert k_nv4[16] is False

    with paged_controls({"B12X_SELECTED_FORWARD_FP8": "1"}):
        k_env = sf._cache_key(
            q,
            kc,
            vc,
            req_ids,
            direct_output=True,
            return_lse=False,
            kv_warps=2,
            selected_forward_fp8=None,
            key_scales=ks,
            value_scales=vs,
        )
    assert k_env == k_fp8_w2


@requires_sm120
@pytest.mark.parametrize(
    "q_heads,kv_heads,seq_len,page_size,gated",
    [
        (4, 1, 137, 16, False),
        (8, 1, 4096, 64, False),
        (16, 1, 4096, 64, True),
        (8, 1, 8192, 16, True),
        (12, 2, 4096, 64, False),
    ],
)
def test_selected_forward_fp8_block128_parity(
    q_heads: int,
    kv_heads: int,
    seq_len: int,
    page_size: int,
    gated: bool,
) -> None:
    """FP8 Tensor Core fp8_block128 direct kernel matches FP32 reference across asymmetric halves."""
    device = torch.device("cuda")
    head_dim = 256
    selection_width = 2048
    rows = 16
    softmax_scale = head_dim**-0.5

    g = torch.Generator(device="cpu").manual_seed(1000 + q_heads * 17 + seq_len)
    logical_pages = math.ceil(seq_len / page_size)
    num_pages = logical_pages + 3
    block_table = (
        torch.randperm(num_pages, generator=g, dtype=torch.int32)[:logical_pages]
        .unsqueeze(0)
        .to(device)
        .contiguous()
    )

    query = torch.randn(
        (rows, q_heads, head_dim), generator=g, dtype=torch.bfloat16
    ).to(device)
    k_raw = torch.randn(
        (seq_len, kv_heads, head_dim), generator=g, dtype=torch.bfloat16
    )
    v_raw = torch.randn(
        (seq_len, kv_heads, head_dim), generator=g, dtype=torch.bfloat16
    )
    # Use a 100x scale ratio between the two 128-element halves in opposite directions.
    k_raw[..., :128] *= 0.05
    k_raw[..., 128:] *= 5.0
    v_raw[..., :128] *= 10.0
    v_raw[..., 128:] *= 0.1
    k_raw[0, :, :128] = 0.0
    v_raw[1, :, 128:] = 0.0
    v_raw[2] = -v_raw[2].abs()
    k_raw, v_raw = k_raw.to(device), v_raw.to(device)

    k_cache = torch.zeros(
        (num_pages, page_size, kv_heads, head_dim),
        dtype=torch.float8_e4m3fn,
        device=device,
    )
    v_cache = torch.zeros_like(k_cache)
    k_scales = torch.zeros(
        (num_pages, page_size, kv_heads, 2), dtype=torch.float32, device=device
    )
    v_scales = torch.zeros_like(k_scales)
    positions = torch.arange(seq_len, device=device, dtype=torch.int64)
    slots = block_table[
        0, torch.div(positions, page_size, rounding_mode="floor")
    ].long() * page_size + torch.remainder(positions, page_size)
    write_fp8_block128_kv(k_raw, v_raw, k_cache, v_cache, k_scales, v_scales, slots)

    request_ids, query_positions, selected = _build_selected_positions(
        rows=rows,
        seq_len=seq_len,
        selection_width=selection_width,
        device=device,
        seed=2000 + seq_len + q_heads,
        include_inactive=True,
    )
    output_gate = (
        torch.randn((rows, q_heads), generator=g, dtype=torch.bfloat16).to(device)
        if gated
        else None
    )

    out_fp8 = torch.empty_like(query)
    out_bf16 = torch.empty_like(query)
    launch_selected_paged_gqa_direct(
        query=query,
        key_cache=k_cache,
        value_cache=v_cache,
        k_descale=None,
        v_descale=None,
        block_table=block_table,
        request_ids=request_ids,
        selected_positions=selected,
        query_positions=query_positions,
        output=out_fp8,
        output_lse=None,
        output_gate=output_gate,
        softmax_scale=softmax_scale,
        kv_warps=2,
        selected_forward_fp8=True,
        key_scales=k_scales,
        value_scales=v_scales,
    )
    launch_selected_paged_gqa_direct(
        query=query,
        key_cache=k_cache,
        value_cache=v_cache,
        k_descale=None,
        v_descale=None,
        block_table=block_table,
        request_ids=request_ids,
        selected_positions=selected,
        query_positions=query_positions,
        output=out_bf16,
        output_lse=None,
        output_gate=output_gate,
        softmax_scale=softmax_scale,
        kv_warps=2,
        selected_forward_fp8=False,
        key_scales=k_scales,
        value_scales=v_scales,
    )
    torch.cuda.synchronize()

    k_deq = _dequantize_fp8_block128(k_cache, k_scales)
    v_deq = _dequantize_fp8_block128(v_cache, v_scales)
    ref_out, _ = _reference_sparse_mqa(
        query=query,
        k_deq=k_deq,
        v_deq=v_deq,
        block_table=block_table,
        request_ids=request_ids,
        selected_positions=selected,
        query_positions=query_positions,
        softmax_scale=softmax_scale,
        output_gate=output_gate,
    )

    assert torch.all(torch.isfinite(out_fp8))
    assert torch.all(out_fp8[-1] == 0.0)
    cos_ref = F.cosine_similarity(
        out_fp8.float().reshape(1, -1), ref_out.float().reshape(1, -1)
    ).item()
    cos_bf16 = F.cosine_similarity(
        out_fp8.float().reshape(1, -1), out_bf16.float().reshape(1, -1)
    ).item()
    assert cos_ref > 0.996, f"FP8 block128 vs FP32 ref cosine too low: {cos_ref}"
    assert cos_bf16 > 0.996, f"FP8 block128 vs BF16-MMA cosine too low: {cos_bf16}"


@requires_sm120
def test_selected_forward_fp8_block128_layouts_uniform_and_cuda_graph() -> None:
    """Verify uniform-scale parity, odd/4B-aligned scale layouts, and CUDA graph replay."""
    device = torch.device("cuda")
    rows, q_heads, kv_heads, head_dim = 16, 16, 1, 256
    page_size, seq_len, selection_width = 64, 4096, 2048
    num_pages = seq_len // page_size + 2
    softmax_scale = head_dim**-0.5

    g = torch.Generator(device="cpu").manual_seed(314159)
    block_table = (
        torch.randperm(num_pages, generator=g, dtype=torch.int32)[
            : seq_len // page_size
        ]
        .unsqueeze(0)
        .to(device)
        .contiguous()
    )
    query = torch.randn(
        (rows, q_heads, head_dim), generator=g, dtype=torch.bfloat16
    ).to(device)
    kc = (
        (torch.randn((num_pages, page_size, kv_heads, head_dim), generator=g) * 1.5)
        .to(torch.float8_e4m3fn)
        .to(device)
    )
    vc = (
        (torch.randn((num_pages, page_size, kv_heads, head_dim), generator=g) * 1.5)
        .to(torch.float8_e4m3fn)
        .to(device)
    )
    request_ids, query_positions, selected = _build_selected_positions(
        rows=rows,
        seq_len=seq_len,
        selection_width=selection_width,
        device=device,
        seed=271828,
        include_inactive=True,
    )

    # 1. Uniform block scales match per-tensor FP8 Tensor Core output.
    k_desc = torch.tensor([0.37], dtype=torch.float32, device=device)
    v_desc = torch.tensor([0.73], dtype=torch.float32, device=device)
    ks_unif = torch.full(
        (num_pages, page_size, kv_heads, 2), 0.37, dtype=torch.float32, device=device
    )
    vs_unif = torch.full(
        (num_pages, page_size, kv_heads, 2), 0.73, dtype=torch.float32, device=device
    )
    out_pt = torch.empty_like(query)
    out_b128 = torch.empty_like(query)
    launch_selected_paged_gqa_direct(
        query=query,
        key_cache=kc,
        value_cache=vc,
        k_descale=k_desc,
        v_descale=v_desc,
        block_table=block_table,
        request_ids=request_ids,
        selected_positions=selected,
        query_positions=query_positions,
        output=out_pt,
        output_lse=None,
        output_gate=None,
        softmax_scale=softmax_scale,
        kv_warps=2,
        selected_forward_fp8=True,
    )
    launch_selected_paged_gqa_direct(
        query=query,
        key_cache=kc,
        value_cache=vc,
        k_descale=None,
        v_descale=None,
        block_table=block_table,
        request_ids=request_ids,
        selected_positions=selected,
        query_positions=query_positions,
        output=out_b128,
        output_lse=None,
        output_gate=None,
        softmax_scale=softmax_scale,
        kv_warps=2,
        selected_forward_fp8=True,
        key_scales=ks_unif,
        value_scales=vs_unif,
    )
    torch.cuda.synchronize()
    cos_unif = F.cosine_similarity(
        out_pt.float().reshape(1, -1), out_b128.float().reshape(1, -1)
    ).item()
    assert cos_unif > 0.99999, f"Uniform-scale parity mismatch: cos={cos_unif}"

    # 2. Odd-stride scales (4B cp.async path) and 4B-aligned even-stride slice.
    ks_odd_pool = torch.zeros(
        (num_pages, page_size, kv_heads, 3), dtype=torch.float32, device=device
    )
    vs_strided_pool = torch.zeros(
        (num_pages, 3, page_size, kv_heads, 2), dtype=torch.float32, device=device
    )
    ks_odd = ks_odd_pool[:, :, :, :2]
    vs_strided = vs_strided_pool[:, 2]
    ks_vals = (
        torch.rand(ks_odd.shape, generator=g, dtype=torch.float32) * 0.015 + 0.005
    ).to(device)
    vs_vals = (
        torch.rand(vs_strided.shape, generator=g, dtype=torch.float32) * 0.015 + 0.005
    ).to(device)
    ks_vals[..., 1] *= 3.5
    vs_vals[..., 0] *= 4.5
    ks_odd.copy_(ks_vals)
    vs_strided.copy_(vs_vals)

    out_odd_fp8 = torch.empty_like(query)
    out_odd_bf16 = torch.empty_like(query)
    launch_selected_paged_gqa_direct(
        query=query,
        key_cache=kc,
        value_cache=vc,
        k_descale=None,
        v_descale=None,
        block_table=block_table,
        request_ids=request_ids,
        selected_positions=selected,
        query_positions=query_positions,
        output=out_odd_fp8,
        output_lse=None,
        output_gate=None,
        softmax_scale=softmax_scale,
        kv_warps=2,
        selected_forward_fp8=True,
        key_scales=ks_odd,
        value_scales=vs_strided,
    )
    launch_selected_paged_gqa_direct(
        query=query,
        key_cache=kc,
        value_cache=vc,
        k_descale=None,
        v_descale=None,
        block_table=block_table,
        request_ids=request_ids,
        selected_positions=selected,
        query_positions=query_positions,
        output=out_odd_bf16,
        output_lse=None,
        output_gate=None,
        softmax_scale=softmax_scale,
        kv_warps=2,
        selected_forward_fp8=False,
        key_scales=ks_odd,
        value_scales=vs_strided,
    )

    n_sc = num_pages * page_size * kv_heads * 2
    ks_flat = torch.empty(n_sc + 1, dtype=torch.float32, device=device)
    vs_flat = torch.empty(n_sc + 1, dtype=torch.float32, device=device)
    ks_4b = ks_flat[1:].view(num_pages, page_size, kv_heads, 2)
    vs_4b = vs_flat[1:].view(num_pages, page_size, kv_heads, 2)
    assert ks_4b.data_ptr() % 8 == 4 and vs_4b.data_ptr() % 8 == 4
    ks_4b.copy_(ks_vals)
    vs_4b.copy_(vs_vals)
    out_4b_fp8 = torch.empty_like(query)
    launch_selected_paged_gqa_direct(
        query=query,
        key_cache=kc,
        value_cache=vc,
        k_descale=None,
        v_descale=None,
        block_table=block_table,
        request_ids=request_ids,
        selected_positions=selected,
        query_positions=query_positions,
        output=out_4b_fp8,
        output_lse=None,
        output_gate=None,
        softmax_scale=softmax_scale,
        kv_warps=2,
        selected_forward_fp8=True,
        key_scales=ks_4b,
        value_scales=vs_4b,
    )
    torch.cuda.synchronize()
    assert torch.equal(out_odd_fp8, out_4b_fp8)
    cos_odd = F.cosine_similarity(
        out_odd_fp8.float().reshape(1, -1), out_odd_bf16.float().reshape(1, -1)
    ).item()
    assert cos_odd > 0.997, f"Odd/4B-aligned scale parity mismatch: cos={cos_odd}"

    # 3. CUDA graph capture with kv_warps=4 after warming with kv_warps=2.
    out_graph = torch.zeros_like(query)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch_selected_paged_gqa_direct(
            query=query,
            key_cache=kc,
            value_cache=vc,
            k_descale=None,
            v_descale=None,
            block_table=block_table,
            request_ids=request_ids,
            selected_positions=selected,
            query_positions=query_positions,
            output=out_graph,
            output_lse=None,
            output_gate=None,
            softmax_scale=softmax_scale,
            kv_warps=4,
            selected_forward_fp8=True,
            key_scales=ks_unif,
            value_scales=vs_unif,
        )
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_graph, out_b128)


@requires_sm120
def test_selected_forward_fp8_block128_intra_tile_v_scale_spike() -> None:
    """1000x intra-tile V-scale spikes stay finite and accurate for spiked, non-spiked, and mixed rows."""
    device = torch.device("cuda")
    rows, q_heads, kv_heads, head_dim = 16, 16, 1, 256
    page_size, seq_len, selection_width = 64, 1024, 256
    num_pages = seq_len // page_size + 2
    softmax_scale = head_dim**-0.5

    g = torch.Generator(device="cpu").manual_seed(20261219)
    block_table = (
        torch.randperm(num_pages, generator=g, dtype=torch.int32)[
            : seq_len // page_size
        ]
        .unsqueeze(0)
        .to(device)
        .contiguous()
    )

    k_raw = torch.randn(
        (seq_len, kv_heads, head_dim), generator=g, dtype=torch.bfloat16
    )
    v_raw = (
        torch.randn((seq_len, kv_heads, head_dim), generator=g, dtype=torch.bfloat16)
        * 0.01
    )
    # Spike 3 tokens per 32-token tile by 1000x across half 0, half 1, and both halves,
    # and zero one token per tile so s_v_max spans both extremes within each tile.
    for tile_start in range(0, seq_len, 32):
        v_raw[tile_start + 0, :, :128] *= 1000.0
        v_raw[tile_start + 13, :, 128:] *= 1000.0
        v_raw[tile_start + 29, :, :] *= 1000.0
        v_raw[tile_start + 7, :, :] = 0.0
    k_raw, v_raw = k_raw.to(device), v_raw.to(device)

    k_cache = torch.zeros(
        (num_pages, page_size, kv_heads, head_dim),
        dtype=torch.float8_e4m3fn,
        device=device,
    )
    v_cache = torch.zeros_like(k_cache)
    k_scales = torch.zeros(
        (num_pages, page_size, kv_heads, 2), dtype=torch.float32, device=device
    )
    v_scales = torch.zeros_like(k_scales)
    positions = torch.arange(seq_len, device=device, dtype=torch.int64)
    slots = block_table[
        0, torch.div(positions, page_size, rounding_mode="floor")
    ].long() * page_size + torch.remainder(positions, page_size)
    write_fp8_block128_kv(k_raw, v_raw, k_cache, v_cache, k_scales, v_scales, slots)

    # Verify each 32-token tile exhibits ~1000x intra-tile V-scale disparity in both halves.
    k_deq = _dequantize_fp8_block128(k_cache, k_scales)
    v_deq = _dequantize_fp8_block128(v_cache, v_scales)
    v_scales_flat = v_scales.reshape(-1, kv_heads, 2)[slots]
    for tile_start in range(0, selection_width, 32):
        tile_vs = v_scales_flat[tile_start : tile_start + 32, 0]
        for half in (0, 1):
            med = tile_vs[:, half].median().item()
            mx = tile_vs[:, half].max().item()
            assert mx / max(med, 1e-12) > 500.0

    # Deterministic selection covering the first 8 full 32-token tiles plus padding on early rows.
    selected = (
        torch.arange(selection_width, device=device, dtype=torch.int32)
        .unsqueeze(0)
        .expand(rows, -1)
        .contiguous()
    )
    query_positions = torch.full((rows,), seq_len - 1, dtype=torch.int64, device=device)
    request_ids = torch.zeros((rows,), dtype=torch.int32, device=device)
    request_ids[-1] = -1

    # Construct 3 query regimes across active rows 0..14:
    # - Rows 0..4: aligned with spiked keys (spiked tokens dominate softmax and test 448 saturation).
    # - Rows 5..9: aligned with non-spiked keys and anti-aligned with spiked keys in the same tile
    #   (non-spiked tokens dominate output despite 1000x tile s_v_max).
    # - Rows 10..14: balanced mix where non-spiked (e ~ 1, v_scale ~ 0.01) and spiked
    #   (e ~ 1e-3, v_scale ~ 10.0) both contribute materially to the output.
    k_seq = k_deq.reshape(-1, kv_heads, head_dim)[slots, 0].float()
    k_unit = F.normalize(k_seq, dim=-1)
    query_f = torch.zeros((rows, q_heads, head_dim), dtype=torch.float32, device=device)
    for r in range(5):
        tile_base = r * 32
        target_k = k_unit[tile_base + 29] + 0.5 * k_unit[tile_base + 0]
        query_f[r] = (target_k * 0.6).unsqueeze(0).expand(q_heads, -1)
    for r in range(5, 10):
        tile_base = (r - 5) * 32
        normal_k = k_unit[tile_base + 3] + k_unit[tile_base + 11]
        spike_k = (
            k_unit[tile_base + 0] + k_unit[tile_base + 13] + k_unit[tile_base + 29]
        )
        # Keep non-spiked tokens dominant while suppressing spiked tokens in the same tile.
        q_vec = normal_k * 1.2 - spike_k * 1.2
        query_f[r] = q_vec.unsqueeze(0).expand(q_heads, -1)
    for r in range(10, 15):
        tile_base = (r - 10) * 32
        normal_k = k_unit[tile_base + 5]
        spike_k = k_unit[tile_base + 29]
        # Score gap ~6.5 gives exp(-6.5) ~ 1.5e-3 so spiked * 1000x and normal * 1x are comparable.
        q_vec = normal_k * 0.9 + spike_k * 0.45
        query_f[r] = q_vec.unsqueeze(0).expand(q_heads, -1)
    query = query_f.to(torch.bfloat16)

    out_fp8 = torch.empty_like(query)
    launch_selected_paged_gqa_direct(
        query=query,
        key_cache=k_cache,
        value_cache=v_cache,
        k_descale=None,
        v_descale=None,
        block_table=block_table,
        request_ids=request_ids,
        selected_positions=selected,
        query_positions=query_positions,
        output=out_fp8,
        output_lse=None,
        output_gate=None,
        softmax_scale=softmax_scale,
        kv_warps=2,
        selected_forward_fp8=True,
        key_scales=k_scales,
        value_scales=v_scales,
    )
    torch.cuda.synchronize()

    ref_out, _ = _reference_sparse_mqa(
        query=query,
        k_deq=k_deq,
        v_deq=v_deq,
        block_table=block_table,
        request_ids=request_ids,
        selected_positions=selected,
        query_positions=query_positions,
        softmax_scale=softmax_scale,
    )

    assert torch.all(torch.isfinite(out_fp8))
    assert torch.all(out_fp8[-1] == 0.0)
    for label, row_slice in (
        ("spiked-dominant", slice(0, 5)),
        ("non-spiked-dominant", slice(5, 10)),
        ("mixed-spiked-and-normal", slice(10, 15)),
    ):
        a = out_fp8[row_slice].float()
        b = ref_out[row_slice].float()
        cos = F.cosine_similarity(a.reshape(1, -1), b.reshape(1, -1)).item()
        rel_l2 = (a - b).norm().item() / max(b.norm().item(), 1e-12)
        assert cos > 0.995, f"{label} cosine too low under 1000x V-scale spike: {cos}"
        assert rel_l2 < 0.10, (
            f"{label} rel_l2 too high under 1000x V-scale spike: {rel_l2}"
        )


@requires_sm120
def test_selected_forward_fp8_block128_prepared_sparse_gqa() -> None:
    """compile_sparse_paged_gqa and launch_sparse_paged_gqa(_prepared=...) support selected_forward_fp8=True."""
    from b12x._lib.compile_plan import program_keys

    device = torch.device("cuda")
    q_heads, kv_heads, head_dim, page_size, selection_width = 16, 1, 256, 64, 2048
    seq_len = 2560
    k_cache, v_cache, k_scales, v_scales, k_deq, v_deq, block_table = (
        _populate_kv_caches(
            seq_len=seq_len,
            kv_heads=kv_heads,
            head_dim=head_dim,
            page_size=page_size,
            kv_mode="fp8_block128",
            device=device,
            seed=777,
        )
    )
    assert k_scales is not None and v_scales is not None

    for rows, splits in ((4, 32), (140, 1)):
        q = (
            torch.randn(rows, q_heads, head_dim, dtype=torch.bfloat16, device=device)
            * 0.2
        )
        req_ids, qpos, selected = _build_selected_positions(
            rows=rows,
            seq_len=seq_len,
            selection_width=selection_width,
            device=device,
            seed=778 + rows,
        )
        meta = lambda t: torch.empty_strided(
            t.shape, t.stride(), dtype=t.dtype, device="meta"
        )
        with compile_only_launches():
            programs = compile_sparse_paged_gqa(
                query=meta(q),
                key_cache=meta(k_cache),
                value_cache=meta(v_cache),
                request_ids=meta(req_ids),
                selected_positions=meta(selected),
                direct_kv_warps=2,
                selected_forward_fp8=True,
                key_scales=meta(k_scales),
                value_scales=meta(v_scales),
            )
        direct_keys = [k.name for k in program_keys(programs["direct"])]
        assert any("selected_forward_fp8" in name for name in direct_keys), (
            f"Expected FP8 Tensor Core direct program, got {direct_keys}"
        )
        load_programs(programs)

        out_prepared = torch.empty_like(q)
        partial = (
            torch.empty(
                rows, splits, q_heads, head_dim, dtype=torch.float32, device=device
            )
            if splits > 1
            else None
        )
        plse = (
            torch.empty(rows, splits, q_heads, dtype=torch.float32, device=device)
            if splits > 1
            else None
        )
        launch_sparse_paged_gqa(
            query=q,
            key_cache=k_cache,
            value_cache=v_cache,
            block_table=block_table,
            request_ids=req_ids,
            selected_positions=selected,
            query_positions=qpos,
            output=out_prepared,
            partial_output=partial,
            partial_lse=plse,
            softmax_scale=head_dim**-0.5,
            block_n=16,
            splits=splits,
            direct_kv_warps=2,
            selected_forward_fp8=True,
            key_scales=k_scales,
            value_scales=v_scales,
            _prepared=programs,
        )
        if splits == 1:
            out_unprepared = torch.empty_like(q)
            launch_sparse_paged_gqa(
                query=q,
                key_cache=k_cache,
                value_cache=v_cache,
                block_table=block_table,
                request_ids=req_ids,
                selected_positions=selected,
                query_positions=qpos,
                output=out_unprepared,
                partial_output=None,
                partial_lse=None,
                softmax_scale=head_dim**-0.5,
                block_n=16,
                splits=1,
                direct_kv_warps=2,
                selected_forward_fp8=True,
                key_scales=k_scales,
                value_scales=v_scales,
            )
        torch.cuda.synchronize()

        if splits == 1:
            assert torch.equal(out_prepared, out_unprepared)

        check = torch.tensor([0, rows // 2, rows - 1], dtype=torch.long, device=device)
        ref_out, _ = _reference_sparse_mqa(
            query=q[check],
            k_deq=k_deq,
            v_deq=v_deq,
            block_table=block_table,
            request_ids=req_ids[check],
            selected_positions=selected[check],
            query_positions=qpos[check],
            softmax_scale=head_dim**-0.5,
        )
        cos = F.cosine_similarity(
            out_prepared[check].float().reshape(1, -1), ref_out.float().reshape(1, -1)
        ).item()
        assert cos > 0.996, (
            f"Prepared sparse GQA (splits={splits}) cosine too low: {cos}"
        )


@requires_sm120
@pytest.mark.parametrize("rows", [64, 96, 128])
def test_qsa_launch_sparse_paged_gqa_direct_override_below_split_limit(rows):
    """Explicit direct=True runs the direct FP8-TC kernel at rows <= split_row_limit."""
    from b12x._lib.compile_plan import program_keys

    device = torch.device("cuda")
    q_heads, kv_heads, head_dim = 16, 1, 256
    page_size, seq_len, selection_width = 64, 4096, 2048
    assert rows <= split_row_limit(kv_heads)

    k_cache, v_cache, k_scales, v_scales, k_deq, v_deq, block_table = (
        _populate_kv_caches(
            seq_len=seq_len,
            kv_heads=kv_heads,
            head_dim=head_dim,
            page_size=page_size,
            kv_mode="fp8_block128",
            device=device,
            seed=901 + rows,
        )
    )
    assert k_scales is not None and v_scales is not None
    torch.manual_seed(902 + rows)
    q = torch.randn(rows, q_heads, head_dim, dtype=torch.bfloat16, device=device) * 0.2
    req_ids, qpos, selected = _build_selected_positions(
        rows=rows,
        seq_len=seq_len,
        selection_width=selection_width,
        device=device,
        seed=903 + rows,
    )
    meta = lambda t: torch.empty_strided(
        t.shape, t.stride(), dtype=t.dtype, device="meta"
    )
    with compile_only_launches():
        programs = compile_sparse_paged_gqa(
            query=meta(q),
            key_cache=meta(k_cache),
            value_cache=meta(v_cache),
            request_ids=meta(req_ids),
            selected_positions=meta(selected),
            direct_kv_warps=2,
            selected_forward_fp8=True,
            key_scales=meta(k_scales),
            value_scales=meta(v_scales),
        )
    load_programs(programs)

    # Compile-only discovery with direct=True must record only the direct FP8 program.
    out_meta = meta(q)
    with compile_only_launches() as recorded:
        launch_sparse_paged_gqa(
            query=meta(q),
            key_cache=meta(k_cache),
            value_cache=meta(v_cache),
            block_table=meta(block_table),
            request_ids=meta(req_ids),
            selected_positions=meta(selected),
            query_positions=meta(qpos),
            output=out_meta,
            partial_output=None,
            partial_lse=None,
            softmax_scale=head_dim**-0.5,
            block_n=16,
            splits=1,
            direct_kv_warps=2,
            selected_forward_fp8=True,
            direct=True,
            key_scales=meta(k_scales),
            value_scales=meta(v_scales),
            _prepared=programs,
        )
    expected_direct_keys = set(program_keys(programs["direct"]))
    assert set(recorded) == expected_direct_keys

    out_prepared = torch.empty_like(q)
    out_unprepared = torch.empty_like(q)
    common = dict(
        query=q,
        key_cache=k_cache,
        value_cache=v_cache,
        block_table=block_table,
        request_ids=req_ids,
        selected_positions=selected,
        query_positions=qpos,
        partial_output=None,
        partial_lse=None,
        softmax_scale=head_dim**-0.5,
        block_n=16,
        splits=1,
        direct_kv_warps=2,
        selected_forward_fp8=True,
        direct=True,
        key_scales=k_scales,
        value_scales=v_scales,
    )
    launch_sparse_paged_gqa(**common, output=out_prepared, _prepared=programs)
    launch_sparse_paged_gqa(**common, output=out_unprepared)
    torch.cuda.synchronize()
    assert torch.equal(out_prepared, out_unprepared)

    # Verify zero-allocation CUDA graph capture and replay.
    out_graph = torch.empty_like(q)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch_sparse_paged_gqa(**common, output=out_graph, _prepared=programs)
    out_graph.zero_()
    alloc_before = torch.cuda.memory_allocated(device)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated(device) == alloc_before
    assert torch.equal(out_graph, out_prepared)

    check = torch.tensor([0, rows // 2, rows - 1], dtype=torch.long, device=device)
    ref_out, _ = _reference_sparse_mqa(
        query=q[check],
        k_deq=k_deq,
        v_deq=v_deq,
        block_table=block_table,
        request_ids=req_ids[check],
        selected_positions=selected[check],
        query_positions=qpos[check],
        softmax_scale=head_dim**-0.5,
    )
    cos = F.cosine_similarity(
        out_prepared[check].float().reshape(1, -1), ref_out.float().reshape(1, -1)
    ).item()
    assert cos > 0.996, f"direct=True prepared cosine too low at rows={rows}: {cos}"

    # Invalid direct/splits combinations and non-contiguous outputs must be rejected.
    with pytest.raises(ValueError, match="direct must be a bool or None"):
        launch_sparse_paged_gqa(**{**common, "direct": 1}, output=out_prepared)
    with pytest.raises(ValueError, match="direct sparse GQA requires splits=1"):
        launch_sparse_paged_gqa(**{**common, "splits": 4}, output=out_prepared)
    noncontig_out = torch.empty(
        (rows, q_heads, head_dim + 16), dtype=torch.bfloat16, device=device
    )[..., :head_dim]
    with pytest.raises(ValueError, match="output must be contiguous"):
        launch_sparse_paged_gqa(**common, output=noncontig_out, _prepared=programs)

    # Explicit direct=False with splits=1 must route through split+merge and require partials.
    with pytest.raises(
        ValueError, match="split sparse GQA requires both partial tensors"
    ):
        launch_sparse_paged_gqa(
            **{**common, "direct": False}, output=out_prepared, _prepared=programs
        )
    partial_out = torch.empty(
        (rows, 1, q_heads, head_dim), dtype=torch.float32, device=device
    )
    partial_lse = torch.empty((rows, 1, q_heads), dtype=torch.float32, device=device)
    split_prepared = torch.empty_like(q)
    split_unprepared = torch.empty_like(q)
    split_common = {
        **common,
        "direct": False,
        "partial_output": partial_out,
        "partial_lse": partial_lse,
    }
    launch_sparse_paged_gqa(**split_common, output=split_prepared, _prepared=programs)
    launch_sparse_paged_gqa(**split_common, output=split_unprepared)
    torch.cuda.synchronize()
    assert torch.equal(split_prepared, split_unprepared)
    split_cos = F.cosine_similarity(
        split_prepared[check].float().reshape(1, -1), ref_out.float().reshape(1, -1)
    ).item()
    assert split_cos > 0.999, (
        f"direct=False prepared cosine too low at rows={rows}: {split_cos}"
    )


def test_cpu_qsa_launch_sparse_paged_gqa_direct_override_contract():
    """CPU contract test for direct=True/False/None validation and compile-only routing."""
    from b12x.attention.qsa import launch_sparse_paged_gqa

    q_heads, kv_heads, head_dim = 16, 1, 256
    num_pages, page_size, topk = 8, 64, 64

    def make_meta_inputs(rows: int):
        q = torch.empty((rows, q_heads, head_dim), dtype=torch.bfloat16, device="meta")
        k_cache = torch.empty(
            (num_pages, page_size, kv_heads, head_dim),
            dtype=torch.float8_e4m3fn,
            device="meta",
        )
        v_cache = torch.empty_like(k_cache)
        k_scales = torch.empty(
            (num_pages, page_size, kv_heads, head_dim // 128),
            dtype=torch.float32,
            device="meta",
        )
        v_scales = torch.empty_like(k_scales)
        block_table = torch.empty((1, num_pages), dtype=torch.int32, device="meta")
        req_ids = torch.empty((rows,), dtype=torch.int32, device="meta")
        selected = torch.empty((rows, topk), dtype=torch.int32, device="meta")
        qpos = torch.empty((rows,), dtype=torch.int32, device="meta")
        out = torch.empty_like(q)
        p_out = torch.empty(
            (rows, 1, q_heads, head_dim), dtype=torch.float32, device="meta"
        )
        p_lse = torch.empty((rows, 1, q_heads), dtype=torch.float32, device="meta")
        return dict(
            query=q,
            key_cache=k_cache,
            value_cache=v_cache,
            block_table=block_table,
            request_ids=req_ids,
            selected_positions=selected,
            query_positions=qpos,
            output=out,
            partial_output=p_out,
            partial_lse=p_lse,
            softmax_scale=head_dim**-0.5,
            block_n=16,
            splits=1,
            direct_kv_warps=2,
            selected_forward_fp8=True,
            key_scales=k_scales,
            value_scales=v_scales,
        )

    from types import SimpleNamespace
    from b12x._lib.compile_plan import ProgramKey

    direct_key = ProgramKey("cute", "direct-hash", "direct")
    split_key = ProgramKey("cute", "split-hash", "split")
    merge_key = ProgramKey("cute", "merge-hash", "merge")
    fake_prepared = {
        "direct": SimpleNamespace(__b12x_programs__=(direct_key,)),
        "split": SimpleNamespace(__b12x_programs__=(split_key,)),
        "merge": SimpleNamespace(__b12x_programs__=(merge_key,)),
    }

    # Below split_row_limit(1)=128: direct=True records direct; direct=False and direct=None record split+merge.
    below = make_meta_inputs(64)
    with compile_only_launches() as rec_direct:
        launch_sparse_paged_gqa(
            **{**below, "partial_output": None, "partial_lse": None},
            direct=True,
            _prepared=fake_prepared,
        )
    assert set(rec_direct) == {direct_key}

    with compile_only_launches() as rec_split_explicit:
        launch_sparse_paged_gqa(**below, direct=False, _prepared=fake_prepared)
    assert set(rec_split_explicit) == {split_key, merge_key}

    with compile_only_launches() as rec_split_default:
        launch_sparse_paged_gqa(**below, direct=None, _prepared=fake_prepared)
    assert set(rec_split_default) == {split_key, merge_key}

    # Above split_row_limit(1)=128: direct=None records direct; direct=False records split+merge.
    above = make_meta_inputs(160)
    with compile_only_launches() as rec_above_default:
        launch_sparse_paged_gqa(
            **{**above, "partial_output": None, "partial_lse": None},
            direct=None,
            _prepared=fake_prepared,
        )
    assert set(rec_above_default) == {direct_key}

    with compile_only_launches() as rec_above_split:
        launch_sparse_paged_gqa(**above, direct=False, _prepared=fake_prepared)
    assert set(rec_above_split) == {split_key, merge_key}

    # Validation checks on CPU without CUDA.
    with pytest.raises(ValueError, match="direct must be a bool or None"):
        launch_sparse_paged_gqa(**below, direct=1, _prepared=fake_prepared)
    with pytest.raises(ValueError, match="direct sparse GQA requires splits=1"):
        launch_sparse_paged_gqa(
            **{**below, "splits": 4}, direct=True, _prepared=fake_prepared
        )
    with pytest.raises(
        ValueError, match="split sparse GQA requires both partial tensors"
    ):
        launch_sparse_paged_gqa(
            **{**below, "partial_output": None, "partial_lse": None},
            direct=None,
            _prepared=fake_prepared,
        )
    with pytest.raises(
        ValueError, match="split sparse GQA requires both partial tensors"
    ):
        with compile_only_launches():
            launch_sparse_paged_gqa(
                **{**above, "partial_output": None, "partial_lse": None},
                direct=False,
            )
