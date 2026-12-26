"""SM120/SM121 correctness and CUDA-graph tests for b12x.sequence.gdp_prefill."""

from __future__ import annotations

from contextlib import ExitStack
from contextvars import ContextVar

import pytest
import torch

from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.preparation import PreparationSession, PreparedCall
from b12x.sequence import gdp_decode, gdp_prefill

from .conftest import require_b12x

_case_resources: ContextVar[ExitStack] = ContextVar("gdp_prefill_case_resources")


@pytest.fixture(autouse=True)
def _prepared_case_lifetime():
    with ExitStack() as resources:
        token = _case_resources.set(resources)
        try:
            yield
        finally:
            _case_resources.reset(token)


def _randn(
    shape: tuple[int, ...],
    *,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
    scale: float = 0.25,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    return (
        torch.randn(shape, dtype=torch.float32, device=device, generator=generator)
        .mul_(scale)
        .to(dtype)
        .contiguous()
    )


def _mistral_gdp_reference_packed(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    recurrent_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    initial_state_indices: torch.Tensor,
    final_state_indices: torch.Tensor,
    num_seqs: int,
    *,
    scale: float | None = None,
    eps: float = 1e-6,
    qk_l2norm: bool = True,
    fused_gate: bool = True,
    decay_lower_bound: float | None = None,
    null_state_index: int | None = None,
    checkpoint_state_indices: torch.Tensor | None = None,
    checkpoint_offsets: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent FP64 reference matching Mistral's gdp.py + gdp_log_decay.py."""
    scale_val = 128**-0.5 if scale is None else float(scale)
    H = k.shape[2]
    heads = q.shape[1]
    device = q.device
    state = recurrent_state.double().clone()
    output = torch.zeros((q.shape[0], heads, 64), dtype=torch.float64, device=device)

    def _is_null(slot: int) -> bool:
        return slot < 0 or (null_state_index is not None and slot == null_state_index)

    rate = torch.exp(A_log.double()) if fused_gate and A_log is not None else None
    bias = dt_bias.double() if fused_gate and dt_bias is not None else None

    for seq in range(num_seqs):
        start = int(cu_seqlens[seq].item())
        end = int(cu_seqlens[seq + 1].item())
        init_slot = int(initial_state_indices[seq].item())
        final_slot = int(final_state_indices[seq].item())
        if _is_null(init_slot):
            S = torch.zeros((heads, 64, 128), dtype=torch.float64, device=device)
        else:
            S = state[init_slot].clone()

        cp_slot = (
            int(checkpoint_state_indices[seq].item())
            if checkpoint_state_indices is not None
            else -1
        )
        cp_off = (
            int(checkpoint_offsets[seq].item()) if checkpoint_offsets is not None else 0
        )

        for rel in range(end - start):
            tok = start + rel
            if fused_gate:
                assert rate is not None and bias is not None
                x = a[tok].double() + bias
                sp = torch.where(x <= 20.0, torch.log1p(torch.exp(x)), x)
                g = -rate * sp
            else:
                g = a[tok].double()
            if decay_lower_bound is not None:
                g = g.clamp_min(float(decay_lower_bound))
            S = S * torch.exp(g)[:, None, None]
            for h in range(H):
                kt = k[tok, :, h, :].double()
                if qk_l2norm:
                    kt = kt * torch.rsqrt((kt * kt).sum(dim=-1, keepdim=True) + eps)
                vt = v[tok, :, h, :].double()
                bt = (
                    torch.sigmoid(b[tok, :, h].double())
                    if fused_gate
                    else b[tok, :, h].double()
                )
                pred = torch.einsum("hvk,hk->hv", S, kt)
                S = S + ((vt - pred) * bt[:, None])[:, :, None] * kt[:, None, :]
            qt = q[tok].double()
            if qk_l2norm:
                qt = qt * torch.rsqrt((qt * qt).sum(dim=-1, keepdim=True) + eps)
            qt = qt * scale_val
            output[tok] = torch.einsum("hvk,hk->hv", S, qt)

            if cp_off > 0 and (rel + 1) == cp_off and not _is_null(cp_slot):
                state[cp_slot].copy_(S)

        if not _is_null(final_slot):
            state[final_slot].copy_(S)

    return output.to(torch.bfloat16), state.float()


def _prepare(
    caps: gdp_prefill.Caps,
    tensors: dict[str, torch.Tensor | None],
    *,
    override: gdp_prefill.GdpPrefillConfig | None = None,
):
    declaration = gdp_prefill.plan(
        caps,
        invocation=gdp_prefill.invocation_from_tensors(**tensors),
        override=override,
    )
    orig_state = tensors["recurrent_state"].clone()
    orig_out = tensors["output"].clone()

    def restore():
        tensors["recurrent_state"].copy_(orig_state)
        tensors["output"].copy_(orig_out)

    def prepare_call(state):
        if "scratch" not in tensors:
            (spec,) = state.layout.scratch_specs()
            tensors["scratch"] = torch.empty(
                spec.shape, dtype=spec.dtype, device=spec.device
            )
        binding = state.bind(**tensors)
        return PreparedCall(run=lambda: state.run(binding), restore=restore)

    resources = _case_resources.get()
    session = resources.enter_context(
        PreparationSession(device=caps.device, autotune=False, compile_workers=0)
    )
    request = declaration.request(name="gdp_prefill", prepare_call=prepare_call)
    resources.enter_context(session.prepare((request,)))
    return declaration, gdp_prefill.bind(declaration, **tensors)


def _make_inputs(
    *,
    device: torch.device,
    seq_lens: list[int],
    heads: int,
    num_householder: int = 3,
    max_tokens: int | None = None,
    max_seqs: int | None = None,
    max_state_slots: int = 16,
    initial_slots: list[int] | None = None,
    final_slots: list[int] | None = None,
    fused_gate: bool = True,
    a_dtype: torch.dtype = torch.bfloat16,
    b_dtype: torch.dtype = torch.bfloat16,
    indices_dtype: torch.dtype = torch.int32,
    seed: int = 1234,
) -> dict[str, torch.Tensor | None]:
    gen = torch.Generator(device=device).manual_seed(seed)
    live_tokens = sum(seq_lens)
    total_tokens = max(live_tokens, max_tokens or live_tokens, 1)
    live_seqs = len(seq_lens)
    seq_cap = max(live_seqs, max_seqs or live_seqs, 1)

    cu = [0]
    for sl in seq_lens:
        cu.append(cu[-1] + sl)
    while len(cu) < seq_cap + 1:
        cu.append(cu[-1])

    q = _randn((total_tokens, heads, 128), device=device, scale=0.4, generator=gen)
    k = _randn(
        (total_tokens, heads, num_householder, 128),
        device=device,
        scale=0.4,
        generator=gen,
    )
    v = _randn(
        (total_tokens, heads, num_householder, 64),
        device=device,
        scale=0.35,
        generator=gen,
    )
    if fused_gate:
        a = _randn(
            (total_tokens, heads),
            device=device,
            dtype=a_dtype,
            scale=0.5,
            generator=gen,
        )
        b = _randn(
            (total_tokens, heads, num_householder),
            device=device,
            dtype=b_dtype,
            scale=0.8,
            generator=gen,
        )
        A_log = (
            torch.randn((heads,), device=device, dtype=torch.float32, generator=gen)
            * 0.5
            - 2.0
        ).contiguous()
        dt_bias = (
            torch.randn((heads,), device=device, dtype=torch.float32, generator=gen)
            * 0.3
            - 1.0
        ).contiguous()
    else:
        a = (
            -torch.rand(
                (total_tokens, heads), device=device, dtype=torch.float32, generator=gen
            )
            * 0.15
        ).contiguous()
        b = (
            torch.sigmoid(
                torch.randn(
                    (total_tokens, heads, num_householder),
                    device=device,
                    dtype=torch.float32,
                    generator=gen,
                )
            )
            .float()
            .contiguous()
        )
        A_log = None
        dt_bias = None

    state = _randn(
        (max_state_slots, heads, 64, 128),
        device=device,
        dtype=torch.float32,
        scale=0.15,
        generator=gen,
    )
    init_list = (
        list(initial_slots)
        if initial_slots is not None
        else [i % max_state_slots for i in range(seq_cap)]
    )
    while len(init_list) < seq_cap:
        init_list.append(-1)
    final_list = list(final_slots) if final_slots is not None else list(init_list)
    while len(final_list) < seq_cap:
        final_list.append(-1)

    return {
        "q": q,
        "k": k,
        "v": v,
        "a": a,
        "b": b,
        "A_log": A_log,
        "dt_bias": dt_bias,
        "recurrent_state": state,
        "cu_seqlens": torch.tensor(cu, dtype=torch.int32, device=device),
        "initial_state_indices": torch.tensor(
            init_list, dtype=indices_dtype, device=device
        ),
        "final_state_indices": torch.tensor(
            final_list, dtype=indices_dtype, device=device
        ),
        "num_seqs": torch.tensor([live_seqs], dtype=torch.int32, device=device),
        "num_tokens": torch.tensor([live_tokens], dtype=torch.int32, device=device),
        "output": torch.full(
            (total_tokens, heads, 64), -7.0, dtype=torch.bfloat16, device=device
        ),
    }


@pytest.mark.parametrize("seq_len", (1, 7, 64, 128, 513, 2048))
def test_single_sequence_lengths(seq_len: int):
    require_b12x()
    device = torch.device("cuda")
    heads = 24
    tensors = _make_inputs(
        device=device,
        seq_lens=[seq_len],
        heads=heads,
        num_householder=3,
        max_state_slots=4,
        initial_slots=[1],
        final_slots=[2],
        seed=100 + seq_len,
    )
    ref_out, ref_state = _mistral_gdp_reference_packed(
        tensors["q"],
        tensors["k"],
        tensors["v"],
        tensors["a"],
        tensors["b"],
        tensors["A_log"],
        tensors["dt_bias"],
        tensors["recurrent_state"],
        tensors["cu_seqlens"],
        tensors["initial_state_indices"],
        tensors["final_state_indices"],
        num_seqs=1,
    )
    caps = gdp_prefill.Caps(
        device=device,
        max_tokens=seq_len,
        max_seqs=1,
        max_state_slots=4,
        heads=heads,
        num_householder=3,
    )
    _, binding = _prepare(caps, tensors)
    out = gdp_prefill.run(binding)
    torch.cuda.synchronize()

    out_diff = (out.float() - ref_out.float()).abs()
    state_diff = (tensors["recurrent_state"][2] - ref_state[2]).abs()
    assert out_diff.max().item() < 6e-3, (
        f"T={seq_len} max out err {out_diff.max().item()}"
    )
    assert out_diff.mean().item() < 1e-3, (
        f"T={seq_len} mean out err {out_diff.mean().item()}"
    )
    assert state_diff.max().item() < 8e-3, (
        f"T={seq_len} max state err {state_diff.max().item()}"
    )
    assert state_diff.mean().item() < 1e-3, (
        f"T={seq_len} mean state err {state_diff.mean().item()}"
    )
    # Untouched slots (0, 1, 3) stay bitwise identical.
    assert torch.equal(tensors["recurrent_state"][0], ref_state[0])
    assert torch.equal(tensors["recurrent_state"][1], ref_state[1])
    assert torch.equal(tensors["recurrent_state"][3], ref_state[3])


@pytest.mark.parametrize("heads", (6, 12, 24))
@pytest.mark.parametrize("num_householder", (1, 2, 3, 4))
def test_heads_and_householder_sweep(heads: int, num_householder: int):
    require_b12x()
    device = torch.device("cuda")
    seq_lens = [1, 17, 64, 95]
    tensors = _make_inputs(
        device=device,
        seq_lens=seq_lens,
        heads=heads,
        num_householder=num_householder,
        max_state_slots=8,
        initial_slots=[1, -1, 3, 5],
        final_slots=[2, 4, 6, 7],
        seed=200 + heads * 10 + num_householder,
    )
    ref_out, ref_state = _mistral_gdp_reference_packed(
        tensors["q"],
        tensors["k"],
        tensors["v"],
        tensors["a"],
        tensors["b"],
        tensors["A_log"],
        tensors["dt_bias"],
        tensors["recurrent_state"],
        tensors["cu_seqlens"],
        tensors["initial_state_indices"],
        tensors["final_state_indices"],
        num_seqs=len(seq_lens),
    )
    caps = gdp_prefill.Caps(
        device=device,
        max_tokens=sum(seq_lens),
        max_seqs=len(seq_lens),
        max_state_slots=8,
        heads=heads,
        num_householder=num_householder,
    )
    _, binding = _prepare(caps, tensors)
    out = gdp_prefill.run(binding)
    torch.cuda.synchronize()

    assert (out.float() - ref_out.float()).abs().max().item() < 6e-3
    assert (tensors["recurrent_state"] - ref_state).abs().max().item() < 8e-3


def test_packed_varlen_empty_null_and_padding_isolation():
    require_b12x()
    device = torch.device("cuda")
    heads = 12
    # Live sequences include: empty (0), short (5), exact chunk (16), long (133),
    # null initial (-1 and null_state_index=0), null final (0 and -1).
    seq_lens = [0, 5, 16, 133, 0, 29]
    init_slots = [2, -1, 0, 4, -1, 6]
    final_slots = [
        3,
        5,
        7,
        8,
        9,
        0,
    ]  # slot 0 is null_state_index -> must not be written!
    tensors = _make_inputs(
        device=device,
        seq_lens=seq_lens,
        heads=heads,
        num_householder=3,
        max_tokens=sum(seq_lens) + 37,  # trailing padded tokens
        max_seqs=len(seq_lens) + 3,  # trailing padded sequences
        max_state_slots=12,
        initial_slots=init_slots,
        final_slots=final_slots,
        seed=303,
    )
    # Mark slot 0 (null) and trailing output rows with sentinels to verify untouched.
    tensors["recurrent_state"][0].fill_(42.5)
    orig_out_tail = tensors["output"][sum(seq_lens) :].clone()
    ref_out, ref_state = _mistral_gdp_reference_packed(
        tensors["q"],
        tensors["k"],
        tensors["v"],
        tensors["a"],
        tensors["b"],
        tensors["A_log"],
        tensors["dt_bias"],
        tensors["recurrent_state"],
        tensors["cu_seqlens"],
        tensors["initial_state_indices"],
        tensors["final_state_indices"],
        num_seqs=len(seq_lens),
        null_state_index=0,
    )
    caps = gdp_prefill.Caps(
        device=device,
        max_tokens=sum(seq_lens) + 37,
        max_seqs=len(seq_lens) + 3,
        max_state_slots=12,
        heads=heads,
        num_householder=3,
        null_state_index=0,
    )
    _, binding = _prepare(caps, tensors)
    out = gdp_prefill.run(binding)
    torch.cuda.synchronize()

    live = sum(seq_lens)
    assert (out[:live].float() - ref_out[:live].float()).abs().max().item() < 6e-3
    assert torch.equal(out[live:], orig_out_tail)
    # Slot 0 (null_state_index) untouched; slot 3 (empty copy from slot 2) exact;
    # slot 9 (empty copy from -1) zeroed!
    assert torch.equal(tensors["recurrent_state"][0], ref_state[0])
    assert torch.equal(tensors["recurrent_state"][3], ref_state[3])
    assert torch.equal(tensors["recurrent_state"][9], torch.zeros_like(ref_state[9]))
    assert (tensors["recurrent_state"] - ref_state).abs().max().item() < 8e-3


@pytest.mark.parametrize("splits", ([64, 128], [7, 53, 109]))
def test_multi_chunk_continuation_matches_unchunked(splits: list[int]):
    """Splitting a prompt into multiple prefill calls matches full unchunked prefill."""
    require_b12x()
    device = torch.device("cuda")
    heads = 12
    total = sum(splits)
    full = _make_inputs(
        device=device,
        seq_lens=[total],
        heads=heads,
        num_householder=3,
        max_state_slots=4,
        initial_slots=[-1],
        final_slots=[1],
        seed=404 + len(splits),
    )
    ref_out, ref_state = _mistral_gdp_reference_packed(
        full["q"],
        full["k"],
        full["v"],
        full["a"],
        full["b"],
        full["A_log"],
        full["dt_bias"],
        full["recurrent_state"],
        full["cu_seqlens"],
        full["initial_state_indices"],
        full["final_state_indices"],
        num_seqs=1,
    )

    # Full single-call prefill
    full_caps = gdp_prefill.Caps(
        device=device,
        max_tokens=total,
        max_seqs=1,
        max_state_slots=4,
        heads=heads,
        num_householder=3,
    )
    _, full_binding = _prepare(full_caps, full)
    full_out = gdp_prefill.run(full_binding).clone()
    full_final_state = full["recurrent_state"][1].clone()

    # Chunked continuation into a separate state pool
    pool = torch.zeros_like(full["recurrent_state"])
    chunk_outs = []
    offset = 0
    for idx, sl in enumerate(splits):
        sub = {
            "q": full["q"][offset : offset + sl].contiguous(),
            "k": full["k"][offset : offset + sl].contiguous(),
            "v": full["v"][offset : offset + sl].contiguous(),
            "a": full["a"][offset : offset + sl].contiguous(),
            "b": full["b"][offset : offset + sl].contiguous(),
            "A_log": full["A_log"],
            "dt_bias": full["dt_bias"],
            "recurrent_state": pool,
            "cu_seqlens": torch.tensor([0, sl], dtype=torch.int32, device=device),
            "initial_state_indices": torch.tensor(
                [-1 if idx == 0 else 1], dtype=torch.int32, device=device
            ),
            "final_state_indices": torch.tensor([1], dtype=torch.int32, device=device),
            "num_seqs": torch.tensor([1], dtype=torch.int32, device=device),
            "num_tokens": torch.tensor([sl], dtype=torch.int32, device=device),
            "output": torch.empty((sl, heads, 64), dtype=torch.bfloat16, device=device),
        }
        caps = gdp_prefill.Caps(
            device=device,
            max_tokens=sl,
            max_seqs=1,
            max_state_slots=4,
            heads=heads,
            num_householder=3,
        )
        _, bnd = _prepare(caps, sub)
        chunk_outs.append(gdp_prefill.run(bnd).clone())
        offset += sl
    torch.cuda.synchronize()
    cat_out = torch.cat(chunk_outs, dim=0)

    # Chunked continuation matches exact FP64 reference AND unchunked kernel output.
    assert (cat_out.float() - ref_out.float()).abs().max().item() < 6e-3
    assert (pool[1] - ref_state[1]).abs().max().item() < 8e-3
    assert (cat_out.float() - full_out.float()).abs().max().item() < 6e-3
    assert (pool[1] - full_final_state).abs().max().item() < 8e-3


def test_strictly_fp32_beta_and_fused_gate_false():
    """Beta stays strictly FP32 (b_logit=7.5 -> 0.999447, never rounded to BF16 1.0)."""
    require_b12x()
    device = torch.device("cuda")
    heads = 6
    T = 48
    tensors = _make_inputs(
        device=device,
        seq_lens=[T],
        heads=heads,
        num_householder=3,
        max_state_slots=4,
        initial_slots=[0],
        final_slots=[1],
        fused_gate=True,
        seed=505,
    )
    tensors["b"].fill_(7.5)
    ref_out, ref_state = _mistral_gdp_reference_packed(
        tensors["q"],
        tensors["k"],
        tensors["v"],
        tensors["a"],
        tensors["b"],
        tensors["A_log"],
        tensors["dt_bias"],
        tensors["recurrent_state"],
        tensors["cu_seqlens"],
        tensors["initial_state_indices"],
        tensors["final_state_indices"],
        num_seqs=1,
    )
    caps = gdp_prefill.Caps(
        device=device,
        max_tokens=T,
        max_seqs=1,
        max_state_slots=4,
        heads=heads,
        num_householder=3,
        fused_gate=True,
    )
    _, binding = _prepare(caps, tensors)
    out = gdp_prefill.run(binding)
    torch.cuda.synchronize()
    assert (out.float() - ref_out.float()).abs().max().item() < 6e-3
    assert (tensors["recurrent_state"][1] - ref_state[1]).abs().max().item() < 8e-3

    # Also test fused_gate=False with precomputed FP32 g and beta + decay_lower_bound.
    tensors_pre = _make_inputs(
        device=device,
        seq_lens=[19, 37],
        heads=heads,
        num_householder=3,
        max_state_slots=4,
        initial_slots=[0, 1],
        final_slots=[2, 3],
        fused_gate=False,
        seed=506,
    )
    ref_out2, ref_state2 = _mistral_gdp_reference_packed(
        tensors_pre["q"],
        tensors_pre["k"],
        tensors_pre["v"],
        tensors_pre["a"],
        tensors_pre["b"],
        None,
        None,
        tensors_pre["recurrent_state"],
        tensors_pre["cu_seqlens"],
        tensors_pre["initial_state_indices"],
        tensors_pre["final_state_indices"],
        num_seqs=2,
        fused_gate=False,
        decay_lower_bound=-0.08,
    )
    caps2 = gdp_prefill.Caps(
        device=device,
        max_tokens=56,
        max_seqs=2,
        max_state_slots=4,
        heads=heads,
        num_householder=3,
        fused_gate=False,
    )
    _, binding2 = _prepare(caps2, tensors_pre)
    out2 = gdp_prefill.run(binding2, decay_lower_bound=-0.08)
    torch.cuda.synchronize()
    assert (out2.float() - ref_out2.float()).abs().max().item() < 6e-3
    assert (tensors_pre["recurrent_state"] - ref_state2).abs().max().item() < 8e-3


def test_strided_mixed_qkv_padded_state_and_int64_indices():
    """Accept zero-copy views from Mistral's packed QKV projection and padded state pool."""
    require_b12x()
    device = torch.device("cuda")
    heads = 12
    H = 3
    seq_lens = [21, 45]
    T = sum(seq_lens)
    gen = torch.Generator(device=device).manual_seed(606)

    q_size = heads * 128
    k_size = heads * H * 128
    v_size = heads * H * 64
    mixed_qkv = _randn(
        (T, q_size + k_size + v_size), device=device, scale=0.35, generator=gen
    )
    q_view = mixed_qkv[:, :q_size].view(T, heads, 128)
    k_view = mixed_qkv[:, q_size : q_size + k_size].view(T, heads, H, 128)
    v_view = mixed_qkv[:, q_size + k_size :].view(T, heads, H, 64)
    assert (
        not q_view.is_contiguous()
        and not k_view.is_contiguous()
        and not v_view.is_contiguous()
    )

    # Padded state pool stride(0)
    raw_pool = _randn(
        (6, heads * 64 * 128 + 256),
        device=device,
        dtype=torch.float32,
        scale=0.15,
        generator=gen,
    )
    state_pool = raw_pool[:, : heads * 64 * 128].view(6, heads, 64, 128)
    assert not state_pool.is_contiguous()

    # Non-contiguous int64 final_state_indices
    idx_table = torch.tensor([[1, 2], [3, 4]], dtype=torch.int64, device=device)
    init_idx = idx_table[:, 0]
    final_idx = idx_table[:, 1]

    tensors = _make_inputs(
        device=device,
        seq_lens=seq_lens,
        heads=heads,
        num_householder=H,
        max_state_slots=6,
        indices_dtype=torch.int64,
        seed=607,
    )
    tensors["q"] = q_view
    tensors["k"] = k_view
    tensors["v"] = v_view
    tensors["recurrent_state"] = state_pool
    tensors["initial_state_indices"] = init_idx
    tensors["final_state_indices"] = final_idx

    ref_out, ref_state = _mistral_gdp_reference_packed(
        q_view,
        k_view,
        v_view,
        tensors["a"],
        tensors["b"],
        tensors["A_log"],
        tensors["dt_bias"],
        state_pool,
        tensors["cu_seqlens"],
        init_idx,
        final_idx,
        num_seqs=2,
    )
    caps = gdp_prefill.Caps(
        device=device,
        max_tokens=T,
        max_seqs=2,
        max_state_slots=6,
        heads=heads,
        num_householder=H,
    )
    _, binding = _prepare(caps, tensors)
    out = gdp_prefill.run(binding)
    torch.cuda.synchronize()
    assert (out.float() - ref_out.float()).abs().max().item() < 6e-3
    assert (state_pool - ref_state).abs().max().item() < 8e-3


@pytest.mark.parametrize("v_split", (16, 32, 64))
@pytest.mark.parametrize("stages", (2, 3))
def test_multi_window_vsplit_stages_and_checkpoints(v_split: int, stages: int):
    """Force multiple windows (window_tiles=4) across varlen sequences + checkpoint export."""
    require_b12x()
    device = torch.device("cuda")
    heads = 6
    seq_lens = [0, 35, 80, 17, 64]
    T = sum(seq_lens)
    tensors = _make_inputs(
        device=device,
        seq_lens=seq_lens,
        heads=heads,
        num_householder=3,
        max_state_slots=16,
        initial_slots=[1, 2, -1, 3, 4],
        final_slots=[5, 6, 7, 8, 9],
        seed=707 + v_split + stages,
    )
    tensors["checkpoint_state_indices"] = torch.tensor(
        [-1, 10, 11, -1, 12], dtype=torch.int32, device=device
    )
    tensors["checkpoint_offsets"] = torch.tensor(
        [0, 16, 48, 0, 64], dtype=torch.int32, device=device
    )
    ref_out, ref_state = _mistral_gdp_reference_packed(
        tensors["q"],
        tensors["k"],
        tensors["v"],
        tensors["a"],
        tensors["b"],
        tensors["A_log"],
        tensors["dt_bias"],
        tensors["recurrent_state"],
        tensors["cu_seqlens"],
        tensors["initial_state_indices"],
        tensors["final_state_indices"],
        num_seqs=len(seq_lens),
        checkpoint_state_indices=tensors["checkpoint_state_indices"],
        checkpoint_offsets=tensors["checkpoint_offsets"],
    )
    caps = gdp_prefill.Caps(
        device=device,
        max_tokens=T,
        max_seqs=len(seq_lens),
        max_state_slots=16,
        heads=heads,
        num_householder=3,
        checkpoint_export=True,
    )
    override = gdp_prefill.GdpPrefillConfig(
        backend="cutedsl", v_split=v_split, stages=stages, window_tiles=4
    )
    plan, binding = _prepare(caps, tensors, override=override)
    assert binding._state.max_windows >= 3
    out = gdp_prefill.run(binding)
    torch.cuda.synchronize()

    assert (out.float() - ref_out.float()).abs().max().item() < 6e-3
    assert (tensors["recurrent_state"] - ref_state).abs().max().item() < 8e-3
    # Verify checkpoint slots 10, 11, 12 specifically match reference.
    for cp_slot in (10, 11, 12):
        assert (
            tensors["recurrent_state"][cp_slot] - ref_state[cp_slot]
        ).abs().max().item() < 8e-3


def test_prefill_to_decode_state_handoff():
    """State written by gdp_prefill continues cleanly through gdp_decode."""
    require_b12x()
    require_b12x()
    device = torch.device("cuda")
    heads = 12
    H = 3
    prefill_len = 73
    decode_steps = 5
    total = prefill_len + decode_steps

    full = _make_inputs(
        device=device,
        seq_lens=[total],
        heads=heads,
        num_householder=H,
        max_state_slots=4,
        initial_slots=[-1],
        final_slots=[1],
        seed=808,
    )
    ref_out, ref_state = _mistral_gdp_reference_packed(
        full["q"],
        full["k"],
        full["v"],
        full["a"],
        full["b"],
        full["A_log"],
        full["dt_bias"],
        full["recurrent_state"],
        full["cu_seqlens"],
        full["initial_state_indices"],
        full["final_state_indices"],
        num_seqs=1,
    )

    pool = torch.zeros_like(full["recurrent_state"])
    prefill_tensors = {
        "q": full["q"][:prefill_len].contiguous(),
        "k": full["k"][:prefill_len].contiguous(),
        "v": full["v"][:prefill_len].contiguous(),
        "a": full["a"][:prefill_len].contiguous(),
        "b": full["b"][:prefill_len].contiguous(),
        "A_log": full["A_log"],
        "dt_bias": full["dt_bias"],
        "recurrent_state": pool,
        "cu_seqlens": torch.tensor([0, prefill_len], dtype=torch.int32, device=device),
        "initial_state_indices": torch.tensor([-1], dtype=torch.int32, device=device),
        "final_state_indices": torch.tensor([1], dtype=torch.int32, device=device),
        "num_seqs": torch.tensor([1], dtype=torch.int32, device=device),
        "num_tokens": torch.tensor([prefill_len], dtype=torch.int32, device=device),
        "output": torch.empty(
            (prefill_len, heads, 64), dtype=torch.bfloat16, device=device
        ),
    }
    p_caps = gdp_prefill.Caps(
        device=device,
        max_tokens=prefill_len,
        max_seqs=1,
        max_state_slots=4,
        heads=heads,
        num_householder=H,
    )
    _, p_binding = _prepare(p_caps, prefill_tensors)
    p_out = gdp_prefill.run(p_binding)

    # Continue with gdp_decode for decode_steps tokens.
    d_caps = gdp_decode.Caps(
        device=device,
        max_tokens=1,
        max_seqs=1,
        max_state_slots=4,
        heads=heads,
        num_householder=H,
        max_width=1,
    )
    d_tensors = {
        "q": full["q"][prefill_len : prefill_len + 1].contiguous(),
        "k": full["k"][prefill_len : prefill_len + 1].contiguous(),
        "v": full["v"][prefill_len : prefill_len + 1].contiguous(),
        "a": full["a"][prefill_len : prefill_len + 1].contiguous(),
        "b": full["b"][prefill_len : prefill_len + 1].contiguous(),
        "A_log": full["A_log"],
        "dt_bias": full["dt_bias"],
        "recurrent_state": pool,
        "query_start_loc": torch.tensor([0, 1], dtype=torch.int32, device=device),
        "state_indices": torch.tensor([1], dtype=torch.int32, device=device),
        "num_seqs": torch.tensor([1], dtype=torch.int32, device=device),
        "num_tokens": torch.tensor([1], dtype=torch.int32, device=device),
        "output": torch.empty((1, heads, 64), dtype=torch.bfloat16, device=device),
    }
    d_decl = gdp_decode.plan(
        d_caps, invocation=gdp_decode.invocation_from_tensors(**d_tensors)
    )
    resources = _case_resources.get()
    d_session = resources.enter_context(
        PreparationSession(device=device, autotune=False, compile_workers=0)
    )
    orig_pool = pool.clone()

    def _d_prepare_call(state):
        (spec,) = state.layout.scratch_specs()
        d_tensors["scratch"] = torch.empty(
            spec.shape, dtype=spec.dtype, device=spec.device
        )
        b = state.bind(**d_tensors)
        return PreparedCall(
            run=lambda: state.run(b), restore=lambda: pool.copy_(orig_pool)
        )

    resources.enter_context(
        d_session.prepare(
            (d_decl.request(name="gdp_decode", prepare_call=_d_prepare_call),)
        )
    )
    d_binding = gdp_decode.bind(d_decl, **d_tensors)

    dec_outs = []
    for step in range(decode_steps):
        idx = prefill_len + step
        d_tensors["q"].copy_(full["q"][idx : idx + 1])
        d_tensors["k"].copy_(full["k"][idx : idx + 1])
        d_tensors["v"].copy_(full["v"][idx : idx + 1])
        d_tensors["a"].copy_(full["a"][idx : idx + 1])
        d_tensors["b"].copy_(full["b"][idx : idx + 1])
        dec_outs.append(gdp_decode.run(d_binding).clone())

    torch.cuda.synchronize()
    combined_out = torch.cat([p_out, *dec_outs], dim=0)
    assert (combined_out.float() - ref_out.float()).abs().max().item() < 6e-3
    assert (pool[1] - ref_state[1]).abs().max().item() < 8e-3


def test_cuda_graph_capture_and_replay_with_mutated_inputs():
    """Capture gdp_prefill in a CUDA graph and replay with mutated inputs/varlen/slots."""
    require_b12x()
    device = torch.device("cuda")
    heads = 12
    H = 3
    max_tokens = 256
    max_seqs = 4
    max_slots = 12

    tensors = _make_inputs(
        device=device,
        seq_lens=[37, 64, 15],
        heads=heads,
        num_householder=H,
        max_tokens=max_tokens,
        max_seqs=max_seqs,
        max_state_slots=max_slots,
        initial_slots=[1, 2, -1],
        final_slots=[4, 5, 6],
        seed=909,
    )
    caps = gdp_prefill.Caps(
        device=device,
        max_tokens=max_tokens,
        max_seqs=max_seqs,
        max_state_slots=max_slots,
        heads=heads,
        num_householder=H,
    )
    _, binding = _prepare(caps, tensors)

    with kernel_resolution_guard():
        # Warmup before capture
        gdp_prefill.run(binding)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            gdp_prefill.run(binding)
        torch.cuda.synchronize()

        # Replay 1: mutate Q/K/V/a/b, cu_seqlens, num_seqs, slots
        gen = torch.Generator(device=device).manual_seed(910)
        seq_lens1 = [19, 111]
        tensors["q"].copy_(
            _randn(tensors["q"].shape, device=device, scale=0.35, generator=gen)
        )
        tensors["k"].copy_(
            _randn(tensors["k"].shape, device=device, scale=0.35, generator=gen)
        )
        tensors["v"].copy_(
            _randn(tensors["v"].shape, device=device, scale=0.3, generator=gen)
        )
        tensors["a"].copy_(
            _randn(tensors["a"].shape, device=device, scale=0.4, generator=gen)
        )
        tensors["b"].copy_(
            _randn(tensors["b"].shape, device=device, scale=0.7, generator=gen)
        )
        tensors["recurrent_state"].copy_(
            _randn(
                tensors["recurrent_state"].shape,
                device=device,
                dtype=torch.float32,
                scale=0.15,
                generator=gen,
            )
        )
        tensors["cu_seqlens"].copy_(
            torch.tensor([0, 19, 130, 130, 130], dtype=torch.int32, device=device)
        )
        tensors["initial_state_indices"].copy_(
            torch.tensor([0, -1, -1, -1], dtype=torch.int32, device=device)
        )
        tensors["final_state_indices"].copy_(
            torch.tensor([7, 8, -1, -1], dtype=torch.int32, device=device)
        )
        tensors["num_seqs"].fill_(2)
        tensors["num_tokens"].fill_(sum(seq_lens1))
        tensors["output"].fill_(-3.0)

        ref_out1, ref_state1 = _mistral_gdp_reference_packed(
            tensors["q"],
            tensors["k"],
            tensors["v"],
            tensors["a"],
            tensors["b"],
            tensors["A_log"],
            tensors["dt_bias"],
            tensors["recurrent_state"],
            tensors["cu_seqlens"],
            tensors["initial_state_indices"],
            tensors["final_state_indices"],
            num_seqs=2,
        )
        alloc_before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        graph.replay()
        torch.cuda.synchronize()
        alloc_after = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        assert alloc_after == alloc_before

        live1 = sum(seq_lens1)
        assert (
            tensors["output"][:live1].float() - ref_out1[:live1].float()
        ).abs().max().item() < 6e-3
        assert (tensors["recurrent_state"] - ref_state1).abs().max().item() < 8e-3

        # Replay 2: 4 sequences including an empty sequence
        seq_lens2 = [0, 50, 77, 13]
        tensors["q"].copy_(
            _randn(tensors["q"].shape, device=device, scale=0.35, generator=gen)
        )
        tensors["k"].copy_(
            _randn(tensors["k"].shape, device=device, scale=0.35, generator=gen)
        )
        tensors["v"].copy_(
            _randn(tensors["v"].shape, device=device, scale=0.3, generator=gen)
        )
        tensors["cu_seqlens"].copy_(
            torch.tensor([0, 0, 50, 127, 140], dtype=torch.int32, device=device)
        )
        tensors["initial_state_indices"].copy_(
            torch.tensor([2, 3, -1, 5], dtype=torch.int32, device=device)
        )
        tensors["final_state_indices"].copy_(
            torch.tensor([9, 10, 11, 1], dtype=torch.int32, device=device)
        )
        tensors["num_seqs"].fill_(4)
        tensors["num_tokens"].fill_(sum(seq_lens2))

        ref_out2, ref_state2 = _mistral_gdp_reference_packed(
            tensors["q"],
            tensors["k"],
            tensors["v"],
            tensors["a"],
            tensors["b"],
            tensors["A_log"],
            tensors["dt_bias"],
            tensors["recurrent_state"],
            tensors["cu_seqlens"],
            tensors["initial_state_indices"],
            tensors["final_state_indices"],
            num_seqs=4,
        )
        alloc_before2 = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        graph.replay()
        torch.cuda.synchronize()
        alloc_after2 = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        assert alloc_after2 == alloc_before2

        live2 = sum(seq_lens2)
        assert (
            tensors["output"][:live2].float() - ref_out2[:live2].float()
        ).abs().max().item() < 6e-3
        assert (tensors["recurrent_state"] - ref_state2).abs().max().item() < 8e-3


def test_prefill_catalog_registration_and_reference_checkpoint_validation():
    """Verify catalog registration and strict reference checkpoint offset semantics."""
    from b12x.preparation.catalog import get_tuning_contract

    contract = get_tuning_contract("sequence.gdp_prefill")
    assert contract.component_id == "sequence.gdp_prefill"

    T, heads, H = 20, 2, 2
    gen = torch.Generator(device="cpu").manual_seed(42)
    q = torch.randn((T, heads, 128), dtype=torch.bfloat16, generator=gen) * 0.25
    k = torch.randn((T, heads, H, 128), dtype=torch.bfloat16, generator=gen) * 0.25
    v = torch.randn((T, heads, H, 64), dtype=torch.bfloat16, generator=gen) * 0.25
    a = -torch.rand((T, heads), dtype=torch.float32, generator=gen) * 0.1
    b = torch.rand((T, heads, H), dtype=torch.float32, generator=gen) * 0.5
    init = torch.randn((heads, 64, 128), dtype=torch.float32, generator=gen) * 0.1

    # checkpoint_offset == 0 disables checkpoint export (does not return initial_state).
    _, _, cp_rec = gdp_prefill.reference.recurrent_gdp(
        q,
        k,
        v,
        a,
        b,
        None,
        None,
        initial_state=init,
        checkpoint_offset=0,
        fused_gate=False,
    )
    _, _, cp_mir = gdp_prefill.reference.chunk_mirror(
        q,
        k,
        v,
        a,
        b,
        None,
        None,
        initial_state=init,
        checkpoint_offset=0,
        fused_gate=False,
    )
    assert cp_rec is None
    assert cp_mir is None

    # Valid chunk-aligned checkpoint offset matches across both oracles.
    _, _, cp_rec16 = gdp_prefill.reference.recurrent_gdp(
        q,
        k,
        v,
        a,
        b,
        None,
        None,
        initial_state=init,
        checkpoint_offset=16,
        fused_gate=False,
    )
    _, _, cp_mir16 = gdp_prefill.reference.chunk_mirror(
        q,
        k,
        v,
        a,
        b,
        None,
        None,
        initial_state=init,
        checkpoint_offset=16,
        fused_gate=False,
        bf16_mma=False,
    )
    assert cp_rec16 is not None and cp_mir16 is not None
    torch.testing.assert_close(cp_rec16, cp_mir16, rtol=1e-4, atol=1e-4)

    # Out-of-range and non-multiple-of-16 offsets fail closed.
    for bad_offset in (-1, 10, 20, 32):
        with pytest.raises(ValueError, match="checkpoint_offset"):
            gdp_prefill.reference.recurrent_gdp(
                q,
                k,
                v,
                a,
                b,
                None,
                None,
                initial_state=init,
                checkpoint_offset=bad_offset,
                fused_gate=False,
            )
        with pytest.raises(ValueError, match="checkpoint_offset"):
            gdp_prefill.reference.chunk_mirror(
                q,
                k,
                v,
                a,
                b,
                None,
                None,
                initial_state=init,
                checkpoint_offset=bad_offset,
                fused_gate=False,
            )


def test_gpu_recurrence_clamps_live_seqs_and_guards_partial_chunk_checkpoints():
    """Verify _RecurrenceKernel clamps num_seqs > seq_capacity and skips out-of-range checkpoints."""
    require_b12x()
    device = torch.device("cuda")
    heads = 4
    # Seq 0: partial tail chunk (len=10) with out-of-range cp_offset=16 (must NOT write slot 8).
    # Seq 1: multi-chunk (len=35) with valid cp_offset=32 (MUST write slot 9).
    # Seq 2: empty sequence (len=0), with num_seqs[0] deliberately set > seq_capacity.
    seq_lens = [10, 35, 0]
    tensors = _make_inputs(
        device=device,
        seq_lens=seq_lens,
        heads=heads,
        num_householder=3,
        max_state_slots=12,
        initial_slots=[1, 2, 3],
        final_slots=[4, 5, 6],
        seed=909,
    )
    sentinel = torch.full((heads, 64, 128), -123.5, dtype=torch.float32, device=device)
    tensors["recurrent_state"][8].copy_(sentinel)
    tensors["recurrent_state"][9].copy_(sentinel)
    tensors["checkpoint_state_indices"] = torch.tensor(
        [8, 9, -1], dtype=torch.int32, device=device
    )
    tensors["checkpoint_offsets"] = torch.tensor(
        [16, 32, 0], dtype=torch.int32, device=device
    )

    ref_out, ref_state = _mistral_gdp_reference_packed(
        tensors["q"],
        tensors["k"],
        tensors["v"],
        tensors["a"],
        tensors["b"],
        tensors["A_log"],
        tensors["dt_bias"],
        tensors["recurrent_state"],
        tensors["cu_seqlens"],
        tensors["initial_state_indices"],
        tensors["final_state_indices"],
        num_seqs=len(seq_lens),
        checkpoint_state_indices=tensors["checkpoint_state_indices"],
        checkpoint_offsets=tensors["checkpoint_offsets"],
    )

    caps = gdp_prefill.Caps(
        device=device,
        max_tokens=sum(seq_lens),
        max_seqs=len(seq_lens),
        max_state_slots=12,
        heads=heads,
        num_householder=3,
        checkpoint_export=True,
    )
    _, binding = _prepare(caps, tensors)
    # Deliberately set num_seqs > seq_capacity to verify _RecurrenceKernel clamps live_seqs.
    tensors["num_seqs"].fill_(len(seq_lens) + 17)
    out = gdp_prefill.run(binding)
    torch.cuda.synchronize()

    assert (out.float() - ref_out.float()).abs().max().item() < 6e-3
    assert (tensors["recurrent_state"] - ref_state).abs().max().item() < 8e-3
    # Partial tail chunk (len=10) must NOT write checkpoint slot 8 at offset 16.
    assert torch.equal(tensors["recurrent_state"][8], sentinel)
    # Valid chunk-aligned checkpoint at offset 32 (len=35) must match reference.
    assert (tensors["recurrent_state"][9] - ref_state[9]).abs().max().item() < 8e-3
    # Empty sequence 2 must copy initial slot 3 -> final slot 6 cleanly without OOB.
    assert torch.equal(tensors["recurrent_state"][6], tensors["recurrent_state"][3])


def test_gpu_sm121_window_budget_geometry_parity_on_sm120():
    """Exercise the SM121 8 MiB window-budget default_config tiling geometry."""
    require_b12x()
    from b12x.preparation import DeviceIdentity
    from b12x.sequence.gdp_prefill._tuning import (
        SM121_WINDOW_BYTES_BUDGET,
        _default_config,
    )

    device = torch.device("cuda")
    heads = 16
    H = 3
    seq_lens = [128, 128]
    tensors = _make_inputs(
        device=device,
        seq_lens=seq_lens,
        heads=heads,
        num_householder=H,
        max_state_slots=8,
        initial_slots=[-1, 1],
        final_slots=[2, 3],
        seed=919,
    )
    caps = gdp_prefill.Caps(
        device=device,
        max_tokens=sum(seq_lens),
        max_seqs=len(seq_lens),
        max_state_slots=8,
        heads=heads,
        num_householder=H,
    )
    sm121 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
    query = gdp_prefill.GdpPrefillQuery(
        heads=heads,
        num_householder=H,
        max_tokens=sum(seq_lens),
        max_seqs=len(seq_lens),
        max_state_slots=8,
    )
    sm121_cfg = _default_config(query, sm121)
    assert sm121_cfg.window_tiles >= 1
    assert (
        sm121_cfg.window_tiles
        * heads
        * gdp_prefill._tuning.RecordLayout.for_householder(H).record_bytes
        <= SM121_WINDOW_BYTES_BUDGET
    )

    ref_out, ref_state = _mistral_gdp_reference_packed(
        tensors["q"],
        tensors["k"],
        tensors["v"],
        tensors["a"],
        tensors["b"],
        tensors["A_log"],
        tensors["dt_bias"],
        tensors["recurrent_state"],
        tensors["cu_seqlens"],
        tensors["initial_state_indices"],
        tensors["final_state_indices"],
        num_seqs=len(seq_lens),
    )
    _, binding = _prepare(caps, tensors, override=sm121_cfg)
    out = gdp_prefill.run(binding)
    torch.cuda.synchronize()
    assert (out.float() - ref_out.float()).abs().max().item() < 6e-3
    assert (tensors["recurrent_state"] - ref_state).abs().max().item() < 8e-3


def test_cpu_default_config_v_split_selection_and_pdl_contract(monkeypatch):
    """Verify SM120 low-batch v_split=16 selection, SMEM budget, and PDL contract."""
    from b12x._lib.utils import pdl as pdl_utils
    from b12x.preparation import DeviceIdentity
    from b12x.sequence.gdp_prefill._cute_kernels import (
        _PrepareKernel,
        _PrologueKernel,
        _RecurrenceKernel,
    )
    from b12x.sequence.gdp_prefill._preparation import _gdp_prefill_pdl_context_key
    from b12x.sequence.gdp_prefill._tuning import (
        _default_config,
        recurrence_shared_bytes,
    )

    sm120 = DeviceIdentity("nvidia", (12, 0), 110, "NVIDIA RTX PRO 5000")
    sm121 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")

    def _query(*, heads: int, max_seqs: int, max_tokens: int = 2048):
        return gdp_prefill.GdpPrefillQuery(
            heads=heads,
            num_householder=3,
            max_tokens=max_tokens,
            max_seqs=max_seqs,
            max_state_slots=16,
        )

    # Low-batch SM120 grids where max_seqs * heads * 4 <= sm_count select v_split=16.
    cfg_b1 = _default_config(_query(heads=12, max_seqs=1), sm120)
    assert cfg_b1.v_split == 16 and cfg_b1.stages == 2
    assert _default_config(_query(heads=12, max_seqs=2), sm120).v_split == 16
    assert _default_config(_query(heads=24, max_seqs=1), sm120).v_split == 16

    # SM121, larger SM120 grids, and unknown devices retain v_split=32.
    assert _default_config(_query(heads=12, max_seqs=1), sm121).v_split == 32
    assert _default_config(_query(heads=12, max_seqs=4), sm120).v_split == 32
    assert _default_config(_query(heads=24, max_seqs=2), sm120).v_split == 32
    assert _default_config(_query(heads=16, max_seqs=2), sm121).v_split == 32
    assert _default_config(_query(heads=12, max_seqs=1), None).v_split == 32

    # Verify preparation context_key isolates both global and op-specific PDL toggles.
    # SM120 enables GDP prefill PDL by default unless explicitly opted out.
    monkeypatch.setattr(pdl_utils, "get_sm_version", lambda _ordinal: 120)
    monkeypatch.delenv("B12X_SM120_CONSUMER_PDL", raising=False)
    monkeypatch.delenv("B12X_GDP_PREFILL_PDL", raising=False)
    assert _gdp_prefill_pdl_context_key(None, None, 0) is True
    monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "0")
    assert _gdp_prefill_pdl_context_key(None, None, 0) is False
    monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "1")
    assert _gdp_prefill_pdl_context_key(None, None, 0) is True
    monkeypatch.setenv("B12X_GDP_PREFILL_PDL", "0")
    assert _gdp_prefill_pdl_context_key(None, None, 0) is False
    monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "0")
    monkeypatch.setenv("B12X_GDP_PREFILL_PDL", "1")
    assert _gdp_prefill_pdl_context_key(None, None, 0) is True

    # H=3 v_split=16 stages=2 fits under 48 KiB SMEM (2 CTAs/SM in 100 KiB carveout).
    assert recurrence_shared_bytes(3, 16, 2, 128) < 48 * 1024

    # Verify use_pdl propagation across all three stage kernel classes.
    for flag in (False, True):
        pk = _PrologueKernel(
            max_seqs=4, tiles_capacity=16, window_tiles=16, max_windows=1, use_pdl=flag
        )
        prepk = _PrepareKernel(
            heads=12,
            num_householder=3,
            tiles_capacity=16,
            window_tiles=16,
            qk_l2norm=True,
            fused_gate=True,
            use_pdl=flag,
        )
        rk = _RecurrenceKernel(
            heads=12,
            num_householder=3,
            tiles_capacity=16,
            window_tiles=16,
            rows=4,
            v_split=16,
            stages=2,
            checkpoint_export=False,
            null_state_index=None,
            use_pdl=flag,
        )
        assert pk.use_pdl is flag
        assert prepk.use_pdl is flag
        assert rk.use_pdl is flag

    # Verify the 16x16 bank-swizzle bijection and folded 128-thread decay coverage.
    for row in range(16):
        mask = ((row >> 1) & 1) | (((row >> 2) & 1) << 3)
        cols = [col ^ mask for col in range(16)]
        assert sorted(cols) == list(range(16))

    covered: list[tuple[int, int]] = []
    for tid in range(128):
        r0 = tid >> 4
        c0 = tid & 15
        if c0 == r0:
            covered.append((r0, r0))
            covered.append((15 - r0, 15 - r0))
        elif c0 < r0:
            covered.append((r0, c0))
        else:
            covered.append((15 - r0, 15 - c0))
    expected = [(ti, tj) for ti in range(16) for tj in range(ti + 1)]
    assert len(covered) == len(expected) == 136
    assert sorted(covered) == expected


@pytest.mark.parametrize("v_split", (16, 32))
@pytest.mark.parametrize("window_tiles", (4, 64))
def test_gpu_pdl_parity_and_vsplit16_32_ragged_h3(v_split: int, window_tiles: int):
    """Verify use_pdl=True matches use_pdl=False bitwise and FP64 reference on ragged H=3."""
    require_b12x()
    from b12x.sequence.gdp_prefill._cute_kernels import (
        compile_prefill_kernels,
        run_prefill,
    )
    from b12x.sequence.gdp_prefill._impl import _bind, _materialize_layout
    from b12x.sequence.gdp_prefill._preparation import _query_from_caps

    device = torch.device("cuda")
    heads = 12
    H = 3
    seq_lens = [1, 15, 17, 63, 129]
    T = sum(seq_lens)

    base = _make_inputs(
        device=device,
        seq_lens=seq_lens,
        heads=heads,
        num_householder=H,
        max_tokens=T + 11,
        max_seqs=len(seq_lens) + 1,
        max_state_slots=12,
        initial_slots=[1, -1, 2, 3, -1],
        final_slots=[4, 5, 6, 7, 8],
        seed=950 + v_split + window_tiles,
    )
    ref_out, ref_state = _mistral_gdp_reference_packed(
        base["q"],
        base["k"],
        base["v"],
        base["a"],
        base["b"],
        base["A_log"],
        base["dt_bias"],
        base["recurrent_state"],
        base["cu_seqlens"],
        base["initial_state_indices"],
        base["final_state_indices"],
        num_seqs=len(seq_lens),
    )
    caps = gdp_prefill.Caps(
        device=device,
        max_tokens=T + 11,
        max_seqs=len(seq_lens) + 1,
        max_state_slots=12,
        heads=heads,
        num_householder=H,
    )
    inv = gdp_prefill.invocation_from_tensors(**base)
    query = _query_from_caps(caps, inv)
    cfg = gdp_prefill.GdpPrefillConfig(
        backend="cutedsl", v_split=v_split, stages=2, window_tiles=window_tiles
    )
    layout = _materialize_layout(caps, cfg)
    ordinal = device.index if device.index is not None else torch.cuda.current_device()
    progs_off = compile_prefill_kernels(layout, query, ordinal, use_pdl=False)
    progs_on = compile_prefill_kernels(layout, query, ordinal, use_pdl=True)
    assert progs_off != progs_on

    results: dict[bool, tuple[torch.Tensor, torch.Tensor]] = {}
    (spec,) = layout.scratch_specs()
    for pdl_flag, progs in ((False, progs_off), (True, progs_on)):
        run_tensors = {
            k: (v.clone() if isinstance(v, torch.Tensor) else v)
            for k, v in base.items()
        }
        run_tensors["scratch"] = torch.empty(
            spec.shape, dtype=spec.dtype, device=spec.device
        )
        binding = _bind(layout, **run_tensors)
        run_prefill(
            binding,
            programs=progs,
            scale=128**-0.5,
            eps=1e-6,
            decay_lower_bound=None,
            windows=layout.max_windows,
        )
        torch.cuda.synchronize()
        results[pdl_flag] = (run_tensors["output"], run_tensors["recurrent_state"])

    out_off, state_off = results[False]
    out_on, state_on = results[True]
    assert torch.equal(out_on, out_off)
    assert torch.equal(state_on, state_off)
    assert (out_on[:T].float() - ref_out[:T].float()).abs().max().item() < 6e-3
    assert (state_on - ref_state).abs().max().item() < 8e-3


@pytest.mark.parametrize("pdl_env", ("0", "1"))
def test_gpu_vsplit16_pdl_cuda_graph_zero_alloc(monkeypatch, pdl_env: str):
    """Capture v_split=16 multi-window H=3 GDP prefill in a CUDA graph with zero replay allocs."""
    require_b12x()
    monkeypatch.delenv("B12X_SM120_CONSUMER_PDL", raising=False)
    monkeypatch.setenv("B12X_GDP_PREFILL_PDL", pdl_env)
    device = torch.device("cuda")
    heads = 12
    H = 3
    max_tokens = 256
    max_seqs = 1
    max_slots = 6

    tensors = _make_inputs(
        device=device,
        seq_lens=[137],
        heads=heads,
        num_householder=H,
        max_tokens=max_tokens,
        max_seqs=max_seqs,
        max_state_slots=max_slots,
        initial_slots=[1],
        final_slots=[2],
        seed=977,
    )
    caps = gdp_prefill.Caps(
        device=device,
        max_tokens=max_tokens,
        max_seqs=max_seqs,
        max_state_slots=max_slots,
        heads=heads,
        num_householder=H,
    )
    override = gdp_prefill.GdpPrefillConfig(
        backend="cutedsl", v_split=16, stages=2, window_tiles=4
    )
    _, binding = _prepare(caps, tensors, override=override)
    assert binding._state.v_split == 16
    assert binding._state.max_windows >= 4

    with kernel_resolution_guard():
        gdp_prefill.run(binding)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            gdp_prefill.run(binding)
        torch.cuda.synchronize()

        gen = torch.Generator(device=device).manual_seed(978)
        for seq_len in (19, 173, 0):
            tensors["q"].copy_(
                _randn(tensors["q"].shape, device=device, scale=0.35, generator=gen)
            )
            tensors["k"].copy_(
                _randn(tensors["k"].shape, device=device, scale=0.35, generator=gen)
            )
            tensors["v"].copy_(
                _randn(tensors["v"].shape, device=device, scale=0.3, generator=gen)
            )
            tensors["a"].copy_(
                _randn(tensors["a"].shape, device=device, scale=0.4, generator=gen)
            )
            tensors["b"].copy_(
                _randn(tensors["b"].shape, device=device, scale=0.7, generator=gen)
            )
            tensors["recurrent_state"].copy_(
                _randn(
                    tensors["recurrent_state"].shape,
                    device=device,
                    dtype=torch.float32,
                    scale=0.15,
                    generator=gen,
                )
            )
            tensors["cu_seqlens"].copy_(
                torch.tensor([0, seq_len], dtype=torch.int32, device=device)
            )
            tensors["initial_state_indices"].copy_(
                torch.tensor([3], dtype=torch.int32, device=device)
            )
            tensors["final_state_indices"].copy_(
                torch.tensor([4], dtype=torch.int32, device=device)
            )
            tensors["num_seqs"].fill_(1)
            tensors["num_tokens"].fill_(seq_len)
            tensors["output"].fill_(-5.0)

            ref_out, ref_state = _mistral_gdp_reference_packed(
                tensors["q"],
                tensors["k"],
                tensors["v"],
                tensors["a"],
                tensors["b"],
                tensors["A_log"],
                tensors["dt_bias"],
                tensors["recurrent_state"],
                tensors["cu_seqlens"],
                tensors["initial_state_indices"],
                tensors["final_state_indices"],
                num_seqs=1,
            )
            alloc_before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
            graph.replay()
            torch.cuda.synchronize()
            alloc_after = torch.cuda.memory_stats(device)["allocation.all.allocated"]
            assert alloc_after == alloc_before

            if seq_len > 0:
                assert (
                    tensors["output"][:seq_len].float() - ref_out[:seq_len].float()
                ).abs().max().item() < 6e-3
                assert (
                    tensors["recurrent_state"] - ref_state
                ).abs().max().item() < 8e-3
            else:
                assert torch.equal(tensors["recurrent_state"][4], ref_state[4])
