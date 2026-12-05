"""Unified poisoned-KV-page sliding-window regression suite across b12x attention.

A zero softmax weight ``P = 0.0`` does not suppress NaN/Inf bit patterns in
unattended V rows during Tensor Core MMA (``0.0 * NaN = NaN``). Whenever a
sliding-window tile loads pre-window rows via page-aligned TMA, chunk-aligned
gather, or tile-aligned contiguous blocks, every out-of-window and tail V lane
must be masked to ``+0.0`` in registers before MMA.

Covers all four b12x sliding-window attention families:
- ``b12x.attention.paged`` (decode + extend TMA, BF16 + FP8, even & odd window starts)
- ``b12x.attention.paged_decode`` (BF16 + FP8)
- ``b12x.attention.varlen`` (contiguous forward: causal left-window + single-tile + bidirectional)
- ``b12x.attention.dense_mla`` (BF16 + FP8)
"""

from __future__ import annotations

import math

import pytest
import torch

from b12x.attention import dense_mla, paged, paged_decode, varlen
from b12x.attention.paged.reference import paged_attention_reference
from b12x.preparation import PreparationSession, PreparedCall, require_prepared

from .test_dense_mla import _bind as _bind_dense_mla
from .test_dense_mla import _prepared_scope as _dense_mla_prepared_scope
from ..conftest import require_b12x

FP8 = torch.float8_e4m3fn


def _fill_poison(tensor: torch.Tensor, value: float) -> None:
    if tensor.dtype == FP8:
        tensor.view(torch.uint8).fill_(0x7F)
    elif math.isnan(value):
        tensor.view(torch.uint16).fill_(0x7FC0)
    else:
        tensor.fill_(value)


def _poison_values(dtype: torch.dtype) -> tuple[float, ...]:
    if dtype == FP8:
        return (float("nan"),)
    return (float("nan"), float("inf"), -float("inf"))


@pytest.mark.parametrize(
    "mode,kv_dtype,q_heads,kv_heads,head_dim,page_size,q_len,cache_len,window_left",
    [
        # Decode BF16 & FP8 across page sizes 64/128, D=128/256, GQA group 4 & 8
        # (exercises plane_bf16_packed, plane_bf16_row0_1x1, plane_fp8_raw,
        # plane_fp8_raw_row0_1x1 / m16n16_b8, and odd/even window_lo).
        ("decode", torch.bfloat16, 16, 4, 128, 64, 1, 200, 100),
        ("decode", torch.bfloat16, 32, 4, 128, 64, 1, 200, 101),
        ("decode", torch.bfloat16, 16, 4, 256, 128, 1, 200, 100),
        ("decode", FP8, 16, 4, 128, 64, 1, 200, 100),
        ("decode", FP8, 32, 4, 256, 64, 1, 200, 101),
        ("decode", FP8, 16, 4, 256, 128, 1, 200, 100),
        # Extend with TMA: Gemma 4 verify/extend geometry (D=256, pg=64) + D=128.
        ("extend", torch.bfloat16, 16, 4, 256, 64, 1, 200, 100),
        ("extend", torch.bfloat16, 16, 4, 256, 64, 2, 200, 100),
        ("extend", torch.bfloat16, 16, 4, 256, 64, 4, 200, 100),
        ("extend", FP8, 16, 4, 256, 64, 1, 200, 100),
        ("extend", FP8, 16, 4, 256, 64, 4, 200, 100),
        ("extend", torch.bfloat16, 16, 4, 256, 64, 4, 4096, 1000),
        ("extend", FP8, 16, 4, 256, 64, 4, 4096, 1000),
        ("extend", torch.bfloat16, 16, 4, 128, 64, 4, 200, 101),
        ("extend", FP8, 16, 4, 128, 64, 4, 200, 101),
    ],
)
@torch.inference_mode()
def test_paged_sliding_window_ignores_poisoned_kv(
    mode: str,
    kv_dtype: torch.dtype,
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    page_size: int,
    q_len: int,
    cache_len: int,
    window_left: int,
) -> None:
    device = require_b12x()
    torch.manual_seed(20261202 + head_dim + page_size + q_len + window_left)

    batch = 1
    table_width = (cache_len + page_size - 1) // page_size
    num_pages = table_width + 1
    capacity = table_width * page_size
    earliest_win = (cache_len - q_len) - window_left
    assert earliest_win > 0, "case must expose a pre-window region"

    q = (torch.randn((q_len, q_heads, head_dim), device=device) * 0.2).bfloat16()
    k = (
        torch.randn((num_pages, page_size, kv_heads, head_dim), device=device) * 0.2
    ).to(kv_dtype)
    v = (
        torch.randn((num_pages, page_size, kv_heads, head_dim), device=device) * 0.2
    ).to(kv_dtype)
    pages = torch.arange(table_width, dtype=torch.int32, device=device).view(1, -1)
    lengths = torch.tensor([cache_len], dtype=torch.int32, device=device)
    cu = torch.tensor([0, q_len], dtype=torch.int32, device=device)
    out = torch.empty_like(q)
    k_descale = (
        torch.ones((batch, kv_heads), dtype=torch.float32, device=device)
        if kv_dtype == FP8
        else None
    )
    v_descale = torch.ones_like(k_descale) if k_descale is not None else None

    # Zero all unattended slots (pre-window + right tail) for the clean control.
    for t in list(range(0, earliest_win)) + list(range(cache_len, capacity)):
        k[t // page_size, t % page_size].view(torch.uint8).zero_()
        v[t // page_size, t % page_size].view(torch.uint8).zero_()
    clean_k, clean_v = k.clone(), v.clone()

    caps = paged.Caps(
        device=device,
        mode=mode,
        dtype=q.dtype,
        kv_dtype=kv_dtype,
        num_q_heads=q_heads,
        num_kv_heads=kv_heads,
        head_dim_qk=head_dim,
        head_dim_vo=head_dim,
        page_size=page_size,
        max_total_q=q_len,
        max_batch=batch,
        max_page_table_width=table_width,
        max_work_items=256,
        max_partial_rows=1024,
        num_cache_pages=num_pages,
        use_cuda_graph=False,
    )
    plan = paged.plan(caps)
    spec = plan.scratch_specs()[0]
    scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
    binding = paged.bind(
        plan,
        scratch=scratch,
        q=q,
        k_cache=k,
        v_cache=v,
        output=out,
        page_table=pages,
        cache_seqlens=lengths,
        cu_seqlens_q=cu,
        active_total_q=q_len,
        k_descale=k_descale,
        v_descale=v_descale,
        window_left=window_left,
    )

    paged.run(binding=binding)
    torch.cuda.synchronize(device)
    clean = out.clone()
    assert bool(torch.isfinite(clean).all().item())

    ref, _ = paged_attention_reference(
        q,
        k,
        v,
        pages,
        lengths,
        cu,
        causal=True,
        window_left=window_left,
        k_descale=k_descale,
        v_descale=v_descale,
    )
    assert (clean - ref).abs().float().max().item() <= 0.025

    unattended = list(range(0, earliest_win)) + list(range(cache_len, capacity))
    for poison in _poison_values(kv_dtype):
        for target in ("key", "value", "both"):
            k.copy_(clean_k)
            v.copy_(clean_v)
            for name, cache in (("key", k), ("value", v)):
                if target in (name, "both"):
                    for t in unattended:
                        _fill_poison(cache[t // page_size, t % page_size], poison)
            paged.run(binding=binding)
            torch.cuda.synchronize(device)
            assert bool(torch.isfinite(out).all().item()), (
                f"non-finite output for target={target} poison={poison}"
            )
            assert torch.equal(out, clean), (
                f"output drifted for target={target} poison={poison}"
            )

    # Positive control: poisoning V only at earliest_win must propagate NaN.
    k.copy_(clean_k)
    v.copy_(clean_v)
    _fill_poison(v[earliest_win // page_size, earliest_win % page_size], float("nan"))
    paged.run(binding=binding)
    torch.cuda.synchronize(device)
    assert bool(torch.isnan(out[0]).any().item()), (
        "live in-window V NaN at earliest_win was unexpectedly hidden"
    )


@pytest.mark.parametrize("kv_dtype", [torch.bfloat16, FP8])
@pytest.mark.parametrize("q_len", [1, 4])
@torch.inference_mode()
def test_paged_decode_sliding_window_ignores_poisoned_kv(
    kv_dtype: torch.dtype,
    q_len: int,
) -> None:
    device = require_b12x()
    torch.manual_seed(20261203 + q_len + (1 if kv_dtype == FP8 else 0))

    q_heads, kv_heads, head_dim = 24, 4, 256
    page_size = 128
    batch = 1
    cache_len = 200
    window_left = 100
    table_width = (cache_len + page_size - 1) // page_size
    num_pages = table_width + 1
    earliest_win = (cache_len - q_len) - window_left

    if not paged_decode.supports(
        num_q_heads=q_heads,
        num_kv_heads=kv_heads,
        head_dim_qk=head_dim,
        head_dim_vo=head_dim,
        page_size=page_size,
        kv_dtype=kv_dtype,
        max_q_per_req=q_len,
        window_left=window_left,
        causal=True,
        has_sinks=False,
    ):
        pytest.skip("unsupported paged_decode geometry")

    q = (torch.randn((q_len, q_heads, head_dim), device=device) * 0.2).bfloat16()
    k = (
        torch.randn((num_pages, page_size, kv_heads, head_dim), device=device) * 0.2
    ).to(kv_dtype)
    v = (
        torch.randn((num_pages, page_size, kv_heads, head_dim), device=device) * 0.2
    ).to(kv_dtype)
    out = torch.empty_like(q)
    pages = torch.arange(table_width, dtype=torch.int32, device=device).view(1, -1)
    lengths = torch.tensor([cache_len], dtype=torch.int32, device=device)
    cu = torch.tensor([0, q_len], dtype=torch.int32, device=device)
    k_descale = (
        torch.ones((batch, kv_heads), dtype=torch.float32, device=device)
        if kv_dtype == FP8
        else None
    )
    v_descale = torch.ones_like(k_descale) if k_descale is not None else None

    for t in list(range(0, earliest_win)) + list(
        range(cache_len, table_width * page_size)
    ):
        k[t // page_size, t % page_size].view(torch.uint8).zero_()
        v[t // page_size, t % page_size].view(torch.uint8).zero_()
    clean_k, clean_v = k.clone(), v.clone()

    caps = paged_decode.Caps(
        device=device,
        num_q_heads=q_heads,
        num_kv_heads=kv_heads,
        head_dim_qk=head_dim,
        head_dim_vo=head_dim,
        page_size=page_size,
        max_batch=batch,
        max_q_per_req=q_len,
        causal=True,
        window_left=window_left,
        has_sinks=False,
        kv_dtype=kv_dtype,
        descale_layout="head",
    )
    plan = paged_decode.plan(caps)
    args = dict(
        q=q,
        k_cache=k,
        v_cache=v,
        output=out,
        page_table=pages,
        cache_seqlens=lengths,
        cu_seqlens_q=cu,
        attention_sink_bias=None,
        k_descale=k_descale,
        v_descale=v_descale,
    )
    scratch = None
    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:

        def prepare(state):
            nonlocal scratch
            scratch = [
                torch.empty(s.shape, dtype=s.dtype, device=device)
                for s in plan.scratch_specs()
            ]
            b = state.bind(plan=plan, scratch=scratch, **args)
            return PreparedCall(
                run=lambda: state.run(b), output=out, owners=(scratch, b)
            )

        session.prepare((plan.request(name="sw-paged-decode", prepare_call=prepare),))
    binding = paged_decode.bind(plan, scratch=scratch, **args)

    paged_decode.run(binding)
    torch.cuda.synchronize(device)
    clean = out.clone()
    assert bool(torch.isfinite(clean).all().item())

    for t in list(range(0, earliest_win)) + list(
        range(cache_len, table_width * page_size)
    ):
        _fill_poison(k[t // page_size, t % page_size], float("nan"))
        _fill_poison(v[t // page_size, t % page_size], float("nan"))
    paged_decode.run(binding)
    torch.cuda.synchronize(device)
    assert bool(torch.isfinite(out).all().item())
    assert torch.equal(out, clean)

    k.copy_(clean_k)
    v.copy_(clean_v)
    _fill_poison(v[earliest_win // page_size, earliest_win % page_size], float("nan"))
    paged_decode.run(binding)
    torch.cuda.synchronize(device)
    assert bool(torch.isnan(out[0]).any().item())


@pytest.mark.parametrize(
    "causal,q_len,k_len,window_size",
    [
        # Multi-tile causal with left overhang in block 0 and right tail in block 1.
        (True, 4, 200, (100, 0)),
        # Single-tile causal with simultaneous left overhang and right tail.
        (True, 1, 120, (50, 0)),
        # Non-causal bidirectional local window: poisons both pre-left and post-right.
        (False, 4, 200, (50, 30)),
    ],
)
@torch.inference_mode()
def test_varlen_sliding_window_ignores_poisoned_kv(
    causal: bool,
    q_len: int,
    k_len: int,
    window_size: tuple[int, int],
) -> None:
    device = torch.device("cuda", require_b12x().index or 0)
    torch.manual_seed(20261204 + q_len + k_len + window_size[0])
    heads, dim = 4, 128
    win_left, win_right = window_size

    q = (torch.randn((q_len, heads, dim), device=device) * 0.2).bfloat16()
    k = (torch.randn((k_len, heads, dim), device=device) * 0.2).bfloat16()
    v = (torch.randn((k_len, heads, dim), device=device) * 0.2).bfloat16()
    cu_q = torch.tensor([0, q_len], dtype=torch.int32, device=device)
    cu_k = torch.tensor([0, k_len], dtype=torch.int32, device=device)

    offset = k_len - q_len
    earliest_win = max(0, offset - win_left)
    latest_win_excl = min(
        k_len,
        q_len + offset if causal else q_len + offset + win_right,
    )
    unattended = list(range(0, earliest_win)) + list(range(latest_win_excl, k_len))
    assert unattended, "case must expose unattended KV rows"
    for t in unattended:
        k[t].zero_()
        v[t].zero_()
    clean_k, clean_v = k.clone(), v.clone()

    decl = varlen.plan(
        q,
        k,
        v,
        cu_q,
        cu_k,
        max_seqlen_q=q_len,
        max_seqlen_k=k_len,
        causal=causal,
        window_size=window_size,
    )

    def prepare(state):
        (spec,) = state.scratch_plan.scratch_specs()
        scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
        b = state.bind(
            scratch=scratch, q=q, k=k, v=v, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k
        )
        return PreparedCall(run=lambda: state.run(b), owners=(scratch,))

    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        session.prepare((decl.request(name="sw-varlen", prepare_call=prepare),))
        state = require_prepared(decl, "attention.varlen", device)
        (spec,) = state.scratch_plan.scratch_specs()
        scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
        binding = varlen.bind(
            decl,
            scratch=scratch,
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            max_seqlen_q=q_len,
            max_seqlen_k=k_len,
        )
        clean, _ = varlen.run(binding)
        torch.cuda.synchronize(device)
        clean = clean.clone()
        assert bool(torch.isfinite(clean).all().item())

        # Reference check
        scores = torch.einsum("qhd,khd->hqk", q.double(), k.double()) / math.sqrt(dim)
        q_pos = torch.arange(q_len, device=device)[:, None] + offset
        k_pos = torch.arange(k_len, device=device)[None, :]
        mask = k_pos < q_pos - win_left
        if causal:
            mask = mask | (k_pos > q_pos)
        else:
            mask = mask | (k_pos > q_pos + win_right)
        scores.masked_fill_(mask[None], -torch.inf)
        ref = torch.einsum("hqk,khd->qhd", scores.softmax(-1), v.double()).float()
        torch.testing.assert_close(clean.float(), ref, atol=0.02, rtol=0.01)

        for poison in _poison_values(torch.bfloat16):
            for target in ("key", "value", "both"):
                k.copy_(clean_k)
                v.copy_(clean_v)
                for name, tensor in (("key", k), ("value", v)):
                    if target in (name, "both"):
                        for t in unattended:
                            _fill_poison(tensor[t], poison)
                out, _ = varlen.run(binding)
                torch.cuda.synchronize(device)
                assert bool(torch.isfinite(out).all().item()), (
                    f"varlen non-finite for target={target} poison={poison}"
                )
                assert torch.equal(out, clean), (
                    f"varlen drifted for target={target} poison={poison}"
                )

        # Positive control: poisoning V only at earliest_win must propagate NaN.
        k.copy_(clean_k)
        v.copy_(clean_v)
        _fill_poison(v[earliest_win], float("nan"))
        ctrl, _ = varlen.run(binding)
        torch.cuda.synchronize(device)
        assert bool(torch.isnan(ctrl[0]).any().item())


@torch.inference_mode()
def test_varlen_bidirectional_window_right_overhang_ignores_poisoned_kv() -> None:
    """In non-causal local attention, post-right-window NaNs must not leak into earlier Q tiles."""
    device = torch.device("cuda", require_b12x().index or 0)
    torch.manual_seed(20261206)
    q_len, k_len, heads, dim = 200, 200, 4, 128
    win_left, win_right = 50, 30

    q = (torch.randn((q_len, heads, dim), device=device) * 0.2).bfloat16()
    k = (torch.randn((k_len, heads, dim), device=device) * 0.2).bfloat16()
    v = (torch.randn((k_len, heads, dim), device=device) * 0.2).bfloat16()
    cu_q = torch.tensor([0, q_len], dtype=torch.int32, device=device)
    cu_k = torch.tensor([0, k_len], dtype=torch.int32, device=device)
    # For Q rows [0..63] (first tile for tile_m <= 64, or [0..127] for tile_m=128):
    # keys >= 158 are beyond row 127 + win_right (127 + 30 = 157).
    right_poison_start = 158
    clean_v = v.clone()
    v[right_poison_start:].zero_()
    zero_v = v.clone()

    decl = varlen.plan(
        q,
        k,
        v,
        cu_q,
        cu_k,
        max_seqlen_q=q_len,
        max_seqlen_k=k_len,
        causal=False,
        window_size=(win_left, win_right),
    )

    def prepare(state):
        (spec,) = state.scratch_plan.scratch_specs()
        scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
        b = state.bind(
            scratch=scratch, q=q, k=k, v=v, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k
        )
        return PreparedCall(run=lambda: state.run(b), owners=(scratch,))

    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        session.prepare((decl.request(name="sw-varlen-right", prepare_call=prepare),))
        state = require_prepared(decl, "attention.varlen", device)
        (spec,) = state.scratch_plan.scratch_specs()
        scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
        binding = varlen.bind(
            decl,
            scratch=scratch,
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            max_seqlen_q=q_len,
            max_seqlen_k=k_len,
        )
        clean, _ = varlen.run(binding)
        torch.cuda.synchronize(device)
        clean_head = clean[:128].clone()
        assert bool(torch.isfinite(clean_head).all().item())

        v.copy_(zero_v)
        _fill_poison(v[right_poison_start:], float("nan"))
        out, _ = varlen.run(binding)
        torch.cuda.synchronize(device)
        assert bool(torch.isfinite(out[:128]).all().item())
        assert torch.equal(out[:128], clean_head)

        # Positive control: row 127 attends to key 157 (= 127 + 30).
        v.copy_(clean_v)
        _fill_poison(v[157], float("nan"))
        ctrl, _ = varlen.run(binding)
        torch.cuda.synchronize(device)
        assert bool(torch.isnan(ctrl[127]).any().item())


@pytest.mark.parametrize(
    "kv_dtype,head_dim,v_head_dim,window_size,cache_len",
    [
        (torch.bfloat16, 576, 512, 128, 200),
        (FP8, 576, 512, 128, 200),
    ],
)
@torch.inference_mode()
def test_dense_mla_sliding_window_ignores_poisoned_kv(
    kv_dtype: torch.dtype,
    head_dim: int,
    v_head_dim: int,
    window_size: int,
    cache_len: int,
) -> None:
    device = require_b12x()
    is_fp8 = kv_dtype == FP8
    page_size = 128
    table_width = (cache_len + page_size - 1) // page_size
    num_pages = table_width + 1
    vis_begin = cache_len - window_size
    torch.manual_seed(20261205 + head_dim + (1 if is_fp8 else 0))

    q = (torch.randn(1, 8, head_dim, device=device) * 0.2).to(kv_dtype)
    cache = (torch.randn(num_pages, page_size, head_dim, device=device) * 0.2).to(
        kv_dtype
    )
    unattended = list(range(0, vis_begin)) + list(
        range(cache_len, table_width * page_size)
    )
    for t in unattended:
        cache[t // page_size, t % page_size].view(torch.uint8).zero_()
    clean_cache = cache.clone()

    page_table = torch.arange(table_width, dtype=torch.int32, device=device).unsqueeze(
        0
    )
    cache_seqlens = torch.tensor([cache_len], dtype=torch.int32, device=device)
    cu_seqlens_q = torch.tensor([0, 1], dtype=torch.int32, device=device)
    output = torch.empty(1, 8, v_head_dim, dtype=torch.bfloat16, device=device)
    q_scale = torch.tensor(1.0, dtype=torch.float32, device=device) if is_fp8 else None
    kv_scale = torch.tensor(1.0, dtype=torch.float32, device=device) if is_fp8 else None

    with _dense_mla_prepared_scope():
        caps = dense_mla.Caps(
            device=device,
            mode="decode",
            dtype=torch.bfloat16,
            q_dtype=kv_dtype,
            kv_dtype=kv_dtype,
            num_q_heads=8,
            page_size=page_size,
            max_total_q=1,
            max_batch=1,
            max_cache_tokens=table_width * page_size,
            max_page_table_width=table_width,
            num_cache_pages=num_pages,
            head_dim=head_dim,
            v_head_dim=v_head_dim,
            physical_record_width=head_dim,
            window_size=window_size,
            causal=True,
        )
        plan = dense_mla.plan(
            caps,
            invocation=dense_mla.invocation_from_tensors(
                caps,
                q=q,
                kv_cache=cache,
                output=output,
                page_table=page_table,
                cache_seqlens=cache_seqlens,
                cu_seqlens_q=cu_seqlens_q,
                kv_scale=kv_scale,
                q_scale=q_scale,
            ),
        )
        binding = _bind_dense_mla(
            plan,
            q=q,
            kv_cache=cache,
            output=output,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
            kv_scale=kv_scale,
            q_scale=q_scale,
            sm_scale=1.0 / (256**0.5),
        )
        clean_out, clean_lse = dense_mla.run(binding=binding)
        torch.cuda.synchronize(device)
        clean_out = clean_out.clone()
        clean_lse = clean_lse.clone()
        assert bool(torch.isfinite(clean_out).all().item())

        for t in unattended:
            _fill_poison(cache[t // page_size, t % page_size], float("nan"))
        poison_out, poison_lse = dense_mla.run(binding=binding)
        torch.cuda.synchronize(device)
        assert bool(torch.isfinite(poison_out).all().item())
        assert bool(torch.isfinite(poison_lse).all().item())
        assert torch.equal(poison_out, clean_out)
        assert torch.equal(poison_lse, clean_lse)

        cache.copy_(clean_cache)
        _fill_poison(cache[vis_begin // page_size, vis_begin % page_size], float("nan"))
        ctrl_out, _ = dense_mla.run(binding=binding)
        torch.cuda.synchronize(device)
        assert bool(torch.isnan(ctrl_out).any().item())
