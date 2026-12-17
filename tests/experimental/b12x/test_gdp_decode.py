"""SM120/SM121 correctness and CUDA-graph tests for b12x.sequence.gdp_decode."""

from __future__ import annotations

from contextlib import ExitStack
from contextvars import ContextVar

import pytest
import torch
import torch.nn.functional as F

from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.preparation import PreparationSession, PreparedCall
from b12x.sequence import gdp_decode

from .conftest import require_b12x

_case_resources: ContextVar[ExitStack] = ContextVar("gdp_decode_case_resources")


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


def _mistral_gdp_reference_step(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state: torch.Tensor,
    *,
    scale: float | None = None,
    eps: float = 1e-6,
    decay_lower_bound: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent FP64 reference matching Mistral's gdp.py + gdp_log_decay.py."""
    scale_val = 128**-0.5 if scale is None else float(scale)
    H = k.shape[2]
    S = state.double().clone()
    out = torch.empty(
        (q.shape[0], q.shape[1], 64), dtype=torch.float64, device=q.device
    )
    rate = torch.exp(A_log.double())
    bias = dt_bias.double()
    for t in range(q.shape[0]):
        x = a[t].double() + bias
        sp = torch.where(x <= 20.0, torch.log1p(torch.exp(x)), x)
        g = -rate * sp
        if decay_lower_bound is not None:
            g = g.clamp_min(float(decay_lower_bound))
        S = S * torch.exp(g)[:, None, None]
        for h in range(H):
            kt = k[t, :, h, :].double()
            kt = kt * torch.rsqrt((kt * kt).sum(dim=-1, keepdim=True) + eps)
            vt = v[t, :, h, :].double()
            bt = torch.sigmoid(b[t, :, h].double())
            pred = torch.einsum("hvk,hk->hv", S, kt)
            S = S + ((vt - pred) * bt[:, None])[:, :, None] * kt[:, None, :]
        qt = q[t].double()
        qt = qt * torch.rsqrt((qt * qt).sum(dim=-1, keepdim=True) + eps) * scale_val
        out[t] = torch.einsum("hvk,hk->hv", S, qt)
    return out.to(torch.bfloat16), S.float()


def _prepare(caps: gdp_decode.Caps, tensors: dict[str, torch.Tensor], *, override=None):
    declaration = gdp_decode.plan(
        caps,
        invocation=gdp_decode.invocation_from_tensors(**tensors),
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
    request = declaration.request(name="gdp_decode", prepare_call=prepare_call)
    resources.enter_context(session.prepare((request,)))
    return declaration, gdp_decode.bind(declaration, **tensors)


@pytest.mark.parametrize("heads", (6, 12, 24))
@pytest.mark.parametrize("batch", (1, 8, 32))
@pytest.mark.parametrize("num_householder", (1, 3))
@torch.no_grad()
def test_single_token_decode_matches_reference_and_skips_invalid_slots(
    heads: int, batch: int, num_householder: int
) -> None:
    device = require_b12x()
    gen = torch.Generator(device=device).manual_seed(
        1000 + heads * 31 + batch * 7 + num_householder
    )
    pool_slots = batch + 6
    caps = gdp_decode.Caps(
        device=device,
        max_tokens=batch,
        max_seqs=batch,
        max_state_slots=pool_slots,
        heads=heads,
        num_householder=num_householder,
        max_width=1,
        null_state_index=0,
    )
    # Mix valid slots, -1 padding slots, and null_state_index=0.
    slots = [i + 2 for i in range(batch)]
    if batch >= 4:
        slots[1] = -1
        slots[batch - 2] = 0
    state_indices = torch.tensor(slots, dtype=torch.int32, device=device)
    query_start_loc = torch.arange(batch + 1, dtype=torch.int32, device=device)
    state = _randn(
        (pool_slots, heads, 64, 128),
        device=device,
        dtype=torch.float32,
        scale=0.1,
        generator=gen,
    )
    state[0].fill_(float("nan"))
    state[1].fill_(3.25)

    tensors = {
        "q": _randn((batch, heads, 128), device=device, generator=gen),
        "k": _randn((batch, heads, num_householder, 128), device=device, generator=gen),
        "v": _randn((batch, heads, num_householder, 64), device=device, generator=gen),
        "a": _randn((batch, heads), device=device, generator=gen),
        "b": _randn((batch, heads, num_householder), device=device, generator=gen),
        "A_log": _randn(
            (heads,), device=device, dtype=torch.float32, scale=0.2, generator=gen
        ),
        "dt_bias": _randn(
            (heads,), device=device, dtype=torch.float32, scale=0.2, generator=gen
        ),
        "recurrent_state": state,
        "query_start_loc": query_start_loc,
        "state_indices": state_indices,
        "num_seqs": torch.tensor([batch], dtype=torch.int32, device=device),
        "num_tokens": torch.tensor([batch], dtype=torch.int32, device=device),
        "output": torch.full(
            (batch, heads, 64), 7.5, dtype=torch.bfloat16, device=device
        ),
    }
    state_before = state.clone()
    _, binding = _prepare(caps, tensors)
    state.copy_(state_before)
    tensors["output"].fill_(7.5)

    gdp_decode.run(binding)
    torch.cuda.synchronize(device)

    for r in range(batch):
        slot = slots[r]
        if slot <= 0:
            assert torch.equal(
                tensors["output"][r],
                torch.zeros((heads, 64), dtype=torch.bfloat16, device=device),
            )
            continue
        exp_out, exp_state = _mistral_gdp_reference_step(
            tensors["q"][r : r + 1],
            tensors["k"][r : r + 1],
            tensors["v"][r : r + 1],
            tensors["a"][r : r + 1],
            tensors["b"][r : r + 1],
            tensors["A_log"],
            tensors["dt_bias"],
            state_before[slot],
        )
        torch.testing.assert_close(
            tensors["output"][r : r + 1], exp_out, rtol=1e-2, atol=2e-3
        )
        torch.testing.assert_close(state[slot], exp_state, rtol=1e-5, atol=1e-5)

    # Null and unused slots are untouched bitwise.
    assert torch.isnan(state[0]).all()
    assert torch.equal(state[1], state_before[1])


@torch.no_grad()
def test_beta_stays_strictly_fp32_without_bf16_rounding() -> None:
    """Beta logits in [6.5, 9.5] snap to 1.0 in BF16; GDP keeps strict FP32 sigmoid."""
    device = require_b12x()
    gen = torch.Generator(device=device).manual_seed(42)
    heads, H = 6, 3
    caps = gdp_decode.Caps(
        device=device,
        max_tokens=1,
        max_seqs=1,
        max_state_slots=2,
        heads=heads,
        num_householder=H,
        max_width=1,
    )
    # Large beta logits where sigmoid(7.5) = 0.999447 != 1.0 (bf16 rounds to 1.0).
    b_logits = torch.full((1, heads, H), 7.5, dtype=torch.float32, device=device)
    state = _randn(
        (2, heads, 64, 128),
        device=device,
        dtype=torch.float32,
        scale=10.0,
        generator=gen,
    )
    v = _randn((1, heads, H, 64), device=device, scale=10.0, generator=gen)
    tensors = {
        "q": _randn((1, heads, 128), device=device, generator=gen),
        "k": _randn((1, heads, H, 128), device=device, generator=gen),
        "v": v,
        "a": torch.full((1, heads), -10.0, dtype=torch.float32, device=device),
        "b": b_logits,
        "A_log": torch.zeros((heads,), dtype=torch.float32, device=device),
        "dt_bias": torch.zeros((heads,), dtype=torch.float32, device=device),
        "recurrent_state": state,
        "query_start_loc": torch.tensor([0, 1], dtype=torch.int32, device=device),
        "state_indices": torch.tensor([1], dtype=torch.int32, device=device),
        "num_seqs": torch.tensor([1], dtype=torch.int32, device=device),
        "num_tokens": torch.tensor([1], dtype=torch.int32, device=device),
        "output": torch.empty((1, heads, 64), dtype=torch.bfloat16, device=device),
    }
    state_before = state.clone()
    _, binding = _prepare(caps, tensors)
    state.copy_(state_before)
    gdp_decode.run(binding)
    torch.cuda.synchronize(device)

    _, fp32_expected = _mistral_gdp_reference_step(
        tensors["q"],
        tensors["k"],
        tensors["v"],
        tensors["a"],
        tensors["b"],
        tensors["A_log"],
        tensors["dt_bias"],
        state_before[1],
    )
    # Compare against what BF16-rounded beta (beta == 1.0) would have produced.
    _, bf16_wrong = _mistral_gdp_reference_step(
        tensors["q"],
        tensors["k"],
        tensors["v"],
        tensors["a"],
        torch.full_like(b_logits, 50.0),
        tensors["A_log"],
        tensors["dt_bias"],
        state_before[1],
    )
    err_fp32 = (state[1] - fp32_expected).abs().max().item()
    err_bf16 = (state[1] - bf16_wrong).abs().max().item()
    assert err_fp32 < 2e-4, f"FP32 beta mismatch: {err_fp32}"
    assert err_bf16 > 5e-3, f"Test signal too weak: {err_bf16}"


@torch.no_grad()
def test_precomputed_gates_and_strided_mixed_qkv_views() -> None:
    """Verify fused_gate=False and zero-copy views sliced from Mistral mixed_qkv/decay_beta."""
    device = require_b12x()
    gen = torch.Generator(device=device).manual_seed(77)
    heads, H, B = 12, 3, 4
    q_dim = heads * 128
    k_dim = heads * H * 128
    v_dim = heads * H * 64
    mixed_qkv = _randn(
        (B, q_dim + k_dim + v_dim + heads * 64), device=device, generator=gen
    )
    q = mixed_qkv[:, :q_dim].view(B, heads, 128)
    k = mixed_qkv[:, q_dim : q_dim + k_dim].view(B, heads, H, 128)
    v = mixed_qkv[:, q_dim + k_dim : q_dim + k_dim + v_dim].view(B, heads, H, 64)

    A_log = _randn(
        (heads,), device=device, dtype=torch.float32, scale=0.2, generator=gen
    )
    dt_bias = _randn(
        (heads,), device=device, dtype=torch.float32, scale=0.2, generator=gen
    )
    decay_beta = _randn((B, heads * (1 + H)), device=device, generator=gen)
    a_raw = decay_beta[:, :heads]
    b_raw = decay_beta[:, heads:].view(B, heads, H)
    g_pre = gdp_decode.reference.gdp_log_decay(a_raw, A_log, dt_bias)
    beta_pre = gdp_decode.reference.gdp_beta(b_raw)

    # Padded state pool stride.
    slot_elems = heads * 64 * 128
    pool_backing = torch.full(
        (B + 2, slot_elems + 32), 11.0, dtype=torch.float32, device=device
    )
    state = pool_backing[:, :slot_elems].view(B + 2, heads, 64, 128)
    state.copy_(
        _randn(
            state.shape, device=device, dtype=torch.float32, scale=0.1, generator=gen
        )
    )
    state_before = state.clone()

    caps = gdp_decode.Caps(
        device=device,
        max_tokens=B,
        max_seqs=B,
        max_state_slots=B + 2,
        heads=heads,
        num_householder=H,
        max_width=1,
        fused_gate=False,
    )
    tensors = {
        "q": q,
        "k": k,
        "v": v,
        "a": g_pre,
        "b": beta_pre,
        "recurrent_state": state,
        "query_start_loc": torch.arange(B + 1, dtype=torch.int32, device=device),
        "state_indices": torch.arange(B, dtype=torch.int64, device=device),
        "num_seqs": torch.tensor([B], dtype=torch.int32, device=device),
        "num_tokens": torch.tensor([B], dtype=torch.int32, device=device),
        "output": torch.empty((B, heads, 64), dtype=torch.bfloat16, device=device),
    }
    _, binding = _prepare(caps, tensors)
    state.copy_(state_before)
    gdp_decode.run(binding)
    torch.cuda.synchronize(device)

    ref_state = state_before.clone()
    ref_out = gdp_decode.reference.gdp_decode_reference(
        q,
        k,
        v,
        g_pre,
        beta_pre,
        None,
        None,
        ref_state,
        tensors["query_start_loc"],
        tensors["state_indices"],
        B,
        B,
        fused_gate=False,
    )
    torch.testing.assert_close(tensors["output"], ref_out, rtol=1e-2, atol=2e-3)
    torch.testing.assert_close(state, ref_state, rtol=1e-5, atol=1e-5)
    assert torch.all(pool_backing[:, slot_elems:] == 11.0)


@pytest.mark.parametrize("width", (2, 3, 4))
@pytest.mark.parametrize("heads", (6, 24))
@torch.no_grad()
def test_speculative_verify_and_commit_all_accepted_lens_bitwise_exact(
    width: int, heads: int
) -> None:
    """Verify width=2..4 + commit for EVERY accepted_len in 0..width is bitwise identical
    to running only accepted_len single-token decodes."""
    device = require_b12x()
    gen = torch.Generator(device=device).manual_seed(2026 + width * 17 + heads)
    H = 3
    # One sequence per accepted_len in 0..width, plus one padding slot (-1).
    accepted_list = list(range(width + 1)) + [width]
    num_seqs = len(accepted_list)
    # Include a ragged window on the last active sequence (length < width) if width >= 3.
    lengths = [width] * num_seqs
    if width >= 3:
        lengths[width] = width - 1
    total_tokens = sum(lengths)
    pool_slots = num_seqs + 4

    caps_verify = gdp_decode.Caps(
        device=device,
        max_tokens=num_seqs * width,
        max_seqs=num_seqs,
        max_state_slots=pool_slots,
        heads=heads,
        num_householder=H,
        max_width=width,
        recover_speculative_state=True,
    )
    caps_single = gdp_decode.Caps(
        device=device,
        max_tokens=1,
        max_seqs=1,
        max_state_slots=pool_slots,
        heads=heads,
        num_householder=H,
        max_width=1,
        recover_speculative_state=False,
    )

    state_init = _randn(
        (pool_slots, heads, 64, 128),
        device=device,
        dtype=torch.float32,
        scale=0.15,
        generator=gen,
    )
    q = _randn((total_tokens, heads, 128), device=device, generator=gen)
    k = _randn((total_tokens, heads, H, 128), device=device, generator=gen)
    v = _randn((total_tokens, heads, H, 64), device=device, generator=gen)
    a = _randn((total_tokens, heads), device=device, generator=gen)
    b = _randn((total_tokens, heads, H), device=device, generator=gen)
    A_log = _randn(
        (heads,), device=device, dtype=torch.float32, scale=0.2, generator=gen
    )
    dt_bias = _randn(
        (heads,), device=device, dtype=torch.float32, scale=0.2, generator=gen
    )

    qsl_list = [0]
    for ln in lengths:
        qsl_list.append(qsl_list[-1] + ln)
    qsl = torch.tensor(qsl_list, dtype=torch.int32, device=device)
    slots_list = list(range(num_seqs - 1)) + [-1]
    state_indices = torch.tensor(slots_list, dtype=torch.int32, device=device)
    accepted_lens = torch.tensor(accepted_list, dtype=torch.int32, device=device)
    # Clamp accepted len to sequence's actual window length.
    for r in range(num_seqs):
        accepted_lens[r] = min(int(accepted_lens[r].item()), lengths[r])

    delta_cache = torch.empty(
        (num_seqs, heads, width, H, 64), dtype=torch.float32, device=device
    )
    k_cache = torch.empty(
        (num_seqs, heads, width, H, 128), dtype=torch.float32, device=device
    )
    decay_cache = torch.empty(
        (num_seqs, heads, width), dtype=torch.float32, device=device
    )

    state_verify = state_init.clone()
    verify_tensors = {
        "q": q,
        "k": k,
        "v": v,
        "a": a,
        "b": b,
        "A_log": A_log,
        "dt_bias": dt_bias,
        "recurrent_state": state_verify,
        "query_start_loc": qsl,
        "state_indices": state_indices,
        "num_seqs": torch.tensor([num_seqs], dtype=torch.int32, device=device),
        "num_tokens": torch.tensor([total_tokens], dtype=torch.int32, device=device),
        "output": torch.full(
            (total_tokens, heads, 64), 9.0, dtype=torch.bfloat16, device=device
        ),
        "delta_cache": delta_cache,
        "k_cache": k_cache,
        "decay_cache": decay_cache,
    }
    verify_plan, verify_binding = _prepare(caps_verify, verify_tensors)
    state_verify.copy_(state_init)
    verify_tensors["output"].fill_(9.0)

    # Step 1: Verify must leave state_verify bitwise unchanged!
    gdp_decode.run(verify_binding)
    torch.cuda.synchronize(device)
    assert torch.equal(state_verify, state_init), (
        "verify must not mutate committed state"
    )

    # Step 2: Commit accepted_lens[r] for every request in one launch.
    commit_binding = gdp_decode.bind_commit(
        verify_plan,
        scratch=verify_tensors["scratch"],
        recurrent_state=state_verify,
        delta_cache=delta_cache,
        k_cache=k_cache,
        decay_cache=decay_cache,
        source_state_indices=state_indices,
        accepted_lens=accepted_lens,
        num_seqs=verify_tensors["num_seqs"],
    )
    gdp_decode.run_commit(commit_binding)
    torch.cuda.synchronize(device)

    # Step 3: Compare output against FP64 reference and committed state against running
    # exactly accepted_len steps of single-token decode!
    ref_state = state_init.clone()
    ref_out = gdp_decode.reference.gdp_verify_and_commit_reference(
        q,
        k,
        v,
        a,
        b,
        A_log,
        dt_bias,
        ref_state,
        qsl,
        state_indices,
        accepted_lens,
        num_seqs,
        total_tokens,
    )
    torch.testing.assert_close(verify_tensors["output"], ref_out, rtol=1e-2, atol=2e-3)
    torch.testing.assert_close(state_verify, ref_state, rtol=1e-5, atol=1e-5)

    # Also prove bitwise (0-ULP) equivalence against running only accepted_len single-token decodes!
    state_serial = state_init.clone()
    one_qsl = torch.tensor([0, 1], dtype=torch.int32, device=device)
    one_num = torch.tensor([1], dtype=torch.int32, device=device)
    one_slot = torch.tensor([0], dtype=torch.int32, device=device)
    single_tensors = {
        "q": q[:1].clone(),
        "k": k[:1].clone(),
        "v": v[:1].clone(),
        "a": a[:1].clone(),
        "b": b[:1].clone(),
        "A_log": A_log,
        "dt_bias": dt_bias,
        "recurrent_state": state_serial,
        "query_start_loc": one_qsl,
        "state_indices": one_slot,
        "num_seqs": one_num,
        "num_tokens": one_num,
        "output": torch.empty((1, heads, 64), dtype=torch.bfloat16, device=device),
    }
    single_plan, _ = _prepare(
        caps_single,
        single_tensors,
        override=gdp_decode.GdpDecodeConfig(backend="cutedsl", block_v=16),
    )
    state_serial.copy_(state_init)
    for r in range(num_seqs):
        slot = slots_list[r]
        if slot < 0:
            continue
        start = qsl_list[r]
        acc = int(accepted_lens[r].item())
        one_slot.fill_(slot)
        for step in range(acc):
            tok = start + step
            b_step = gdp_decode.bind(
                single_plan,
                scratch=single_tensors["scratch"],
                q=q[tok : tok + 1],
                k=k[tok : tok + 1],
                v=v[tok : tok + 1],
                a=a[tok : tok + 1],
                b=b[tok : tok + 1],
                A_log=A_log,
                dt_bias=dt_bias,
                recurrent_state=state_serial,
                query_start_loc=one_qsl,
                state_indices=one_slot,
                num_seqs=one_num,
                num_tokens=one_num,
                output=single_tensors["output"],
            )
            gdp_decode.run(b_step)
    torch.cuda.synchronize(device)
    assert torch.equal(state_verify, state_serial), (
        f"Commit differed from {accepted_list} serial decode steps: "
        f"max diff={(state_verify - state_serial).abs().max().item()}"
    )


@torch.no_grad()
def test_multi_layer_commit_matches_single_layer_commit_bitwise() -> None:
    device = require_b12x()
    gen = torch.Generator(device=device).manual_seed(909)
    layers, batch, heads, width, H = 4, 5, 12, 4, 3
    pool_slots = batch + 3
    total_tokens = batch * width
    caps = gdp_decode.Caps(
        device=device,
        max_tokens=total_tokens,
        max_seqs=batch,
        max_state_slots=pool_slots,
        heads=heads,
        num_householder=H,
        max_width=width,
        recover_speculative_state=True,
    )
    qsl = torch.arange(0, total_tokens + 1, width, dtype=torch.int32, device=device)
    slots = torch.tensor([0, 2, -1, 4, 5], dtype=torch.int32, device=device)
    accepted = torch.tensor([0, 1, 3, 2, 4], dtype=torch.int32, device=device)
    num_seqs = torch.tensor([batch], dtype=torch.int32, device=device)
    num_tokens = torch.tensor([total_tokens], dtype=torch.int32, device=device)

    states_multi = [
        _randn(
            (pool_slots, heads, 64, 128),
            device=device,
            dtype=torch.float32,
            scale=0.1,
            generator=gen,
        )
        for _ in range(layers)
    ]
    states_single = [s.clone() for s in states_multi]
    delta_all = torch.empty(
        (layers, batch, heads, width, H, 64), dtype=torch.float32, device=device
    )
    k_all = torch.empty(
        (layers, batch, heads, width, H, 128), dtype=torch.float32, device=device
    )
    decay_all = torch.empty(
        (layers, batch, heads, width), dtype=torch.float32, device=device
    )

    plan = None
    scratch = None
    for layer in range(layers):
        t_dict = {
            "q": _randn((total_tokens, heads, 128), device=device, generator=gen),
            "k": _randn((total_tokens, heads, H, 128), device=device, generator=gen),
            "v": _randn((total_tokens, heads, H, 64), device=device, generator=gen),
            "a": _randn((total_tokens, heads), device=device, generator=gen),
            "b": _randn((total_tokens, heads, H), device=device, generator=gen),
            "A_log": _randn(
                (heads,), device=device, dtype=torch.float32, scale=0.2, generator=gen
            ),
            "dt_bias": _randn(
                (heads,), device=device, dtype=torch.float32, scale=0.2, generator=gen
            ),
            "recurrent_state": states_multi[layer],
            "query_start_loc": qsl,
            "state_indices": slots,
            "num_seqs": num_seqs,
            "num_tokens": num_tokens,
            "output": torch.empty(
                (total_tokens, heads, 64), dtype=torch.bfloat16, device=device
            ),
            "delta_cache": delta_all[layer],
            "k_cache": k_all[layer],
            "decay_cache": decay_all[layer],
        }
        if plan is None:
            plan, binding = _prepare(caps, t_dict)
            scratch = t_dict["scratch"]
            states_multi[layer].copy_(states_single[layer])
        else:
            binding = gdp_decode.bind(plan, scratch=scratch, **t_dict)
        gdp_decode.run(binding)
        c_binding = gdp_decode.bind_commit(
            plan,
            scratch=scratch,
            recurrent_state=states_single[layer],
            delta_cache=delta_all[layer],
            k_cache=k_all[layer],
            decay_cache=decay_all[layer],
            source_state_indices=slots,
            accepted_lens=accepted,
            num_seqs=num_seqs,
        )
        gdp_decode.run_commit(c_binding)

    state_base_addrs = torch.tensor(
        [s.data_ptr() for s in states_multi], dtype=torch.int64, device=device
    )
    state_slot_strides = torch.tensor(
        [s.stride(0) for s in states_multi], dtype=torch.int64, device=device
    )
    multi_binding = gdp_decode.bind_multi_layer_commit(
        plan,
        scratch=scratch,
        state_base_addrs=state_base_addrs,
        state_slot_strides=state_slot_strides,
        delta_cache=delta_all,
        k_cache=k_all,
        decay_cache=decay_all,
        source_state_indices=slots,
        accepted_lens=accepted,
        num_seqs=num_seqs,
    )
    gdp_decode.run_multi_layer_commit(multi_binding)
    torch.cuda.synchronize(device)

    for layer in range(layers):
        assert torch.equal(states_multi[layer], states_single[layer]), (
            f"Layer {layer} multi-layer commit mismatch"
        )


@torch.no_grad()
def test_cuda_graph_capture_and_replay_decode_and_verify_commit() -> None:
    """Capture both single-token decode and verify+commit in CUDA graphs and replay
    with mutated inputs, slots, num_seqs, and accepted_lens with zero allocations."""
    device = require_b12x()
    gen = torch.Generator(device=device).manual_seed(555)
    heads, H, max_seqs, width = 24, 3, 4, 4
    pool_slots = 10
    max_tokens = max_seqs * width
    caps = gdp_decode.Caps(
        device=device,
        max_tokens=max_tokens,
        max_seqs=max_seqs,
        max_state_slots=pool_slots,
        heads=heads,
        num_householder=H,
        max_width=width,
        recover_speculative_state=True,
    )
    state = _randn(
        (pool_slots, heads, 64, 128),
        device=device,
        dtype=torch.float32,
        scale=0.1,
        generator=gen,
    )
    q = _randn((max_tokens, heads, 128), device=device, generator=gen)
    k = _randn((max_tokens, heads, H, 128), device=device, generator=gen)
    v = _randn((max_tokens, heads, H, 64), device=device, generator=gen)
    a = _randn((max_tokens, heads), device=device, generator=gen)
    b = _randn((max_tokens, heads, H), device=device, generator=gen)
    A_log = _randn(
        (heads,), device=device, dtype=torch.float32, scale=0.2, generator=gen
    )
    dt_bias = _randn(
        (heads,), device=device, dtype=torch.float32, scale=0.2, generator=gen
    )
    qsl = torch.arange(0, max_tokens + 1, width, dtype=torch.int32, device=device)
    slots = torch.tensor([1, 2, -1, 4], dtype=torch.int32, device=device)
    accepted = torch.tensor([2, 0, 3, 4], dtype=torch.int32, device=device)
    num_seqs = torch.tensor([max_seqs], dtype=torch.int32, device=device)
    num_tokens = torch.tensor([max_tokens], dtype=torch.int32, device=device)
    output = torch.empty((max_tokens, heads, 64), dtype=torch.bfloat16, device=device)
    delta_cache = torch.empty(
        (max_seqs, heads, width, H, 64), dtype=torch.float32, device=device
    )
    k_cache = torch.empty(
        (max_seqs, heads, width, H, 128), dtype=torch.float32, device=device
    )
    decay_cache = torch.empty(
        (max_seqs, heads, width), dtype=torch.float32, device=device
    )

    tensors = {
        "q": q,
        "k": k,
        "v": v,
        "a": a,
        "b": b,
        "A_log": A_log,
        "dt_bias": dt_bias,
        "recurrent_state": state,
        "query_start_loc": qsl,
        "state_indices": slots,
        "num_seqs": num_seqs,
        "num_tokens": num_tokens,
        "output": output,
        "delta_cache": delta_cache,
        "k_cache": k_cache,
        "decay_cache": decay_cache,
    }
    plan, v_binding = _prepare(caps, tensors)
    c_binding = gdp_decode.bind_commit(
        plan,
        scratch=tensors["scratch"],
        recurrent_state=state,
        delta_cache=delta_cache,
        k_cache=k_cache,
        decay_cache=decay_cache,
        source_state_indices=slots,
        accepted_lens=accepted,
        num_seqs=num_seqs,
    )

    # Warmup once on side stream, then capture verify + commit together under kernel_resolution_guard.
    state_snap = state.clone()
    with kernel_resolution_guard("GDP decode CUDA graph capture/replay"):
        gdp_decode.run(v_binding)
        gdp_decode.run_commit(c_binding)
        torch.cuda.synchronize(device)
        state.copy_(state_snap)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            gdp_decode.run(v_binding)
            gdp_decode.run_commit(c_binding)

        # Replay 1: initial configuration
        state.copy_(state_snap)
        alloc_before = torch.cuda.memory_stats()["allocation.all.allocated"]
        graph.replay()
        torch.cuda.synchronize(device)
        assert torch.cuda.memory_stats()["allocation.all.allocated"] == alloc_before

        ref_state = state_snap.clone()
        ref_out = gdp_decode.reference.gdp_verify_and_commit_reference(
            q,
            k,
            v,
            a,
            b,
            A_log,
            dt_bias,
            ref_state,
            qsl,
            slots,
            accepted,
            max_seqs,
            max_tokens,
        )
        torch.testing.assert_close(output, ref_out, rtol=1e-2, atol=2e-3)
        torch.testing.assert_close(state, ref_state, rtol=1e-5, atol=1e-5)

        # Replay 2: mutate inputs, slots (swap active/padding), num_seqs, and accepted_lens!
        state_snap2 = state.clone()
        q.copy_(_randn(q.shape, device=device, generator=gen))
        k.copy_(_randn(k.shape, device=device, generator=gen))
        v.copy_(_randn(v.shape, device=device, generator=gen))
        a.copy_(_randn(a.shape, device=device, generator=gen))
        b.copy_(_randn(b.shape, device=device, generator=gen))
        slots.copy_(torch.tensor([-1, 5, 6, 7], dtype=torch.int32, device=device))
        accepted.copy_(torch.tensor([4, 3, 1, 0], dtype=torch.int32, device=device))
        num_seqs.fill_(3)
        qsl.copy_(torch.tensor([0, 4, 7, 9, 9], dtype=torch.int32, device=device))
        num_tokens.fill_(9)

        alloc_before2 = torch.cuda.memory_stats()["allocation.all.allocated"]
        graph.replay()
        torch.cuda.synchronize(device)
        assert torch.cuda.memory_stats()["allocation.all.allocated"] == alloc_before2

        ref_state2 = state_snap2.clone()
        ref_out2 = gdp_decode.reference.gdp_verify_and_commit_reference(
            q, k, v, a, b, A_log, dt_bias, ref_state2, qsl, slots, accepted, 3, 9
        )
        torch.testing.assert_close(output[:9], ref_out2[:9], rtol=1e-2, atol=2e-3)
        torch.testing.assert_close(state, ref_state2, rtol=1e-5, atol=1e-5)
        graph.reset()


def test_multi_layer_commit_op_declares_mutable_schema_and_catalog_registration():
    """Verify multi-layer commit op is mutable under torch.compile and registered in catalog."""
    from b12x.preparation.catalog import get_tuning_contract

    _ = gdp_decode.gdp_decode_multi_layer_commit_out
    op = torch.ops.b12x.gdp_decode_multi_layer_commit.default
    assert op._schema.is_mutable

    contract = get_tuning_contract("sequence.gdp_decode")
    assert contract.component_id == "sequence.gdp_decode"

    with pytest.raises(ValueError, match="gridDim.x"):
        gdp_decode.Caps(
            device=torch.device("cuda", 0),
            max_tokens=1,
            max_seqs=1 << 24,
            max_state_slots=1,
            heads=32,
            num_householder=1,
            max_width=1,
        )

    bad_query = gdp_decode.GdpDecodeQuery(
        heads=32,
        num_householder=1,
        max_seqs=1 << 24,
        max_tokens=1,
        max_width=1,
        max_state_slots=1,
    )
    with pytest.raises(ValueError, match="gridDim.x"):
        contract.validate_query(bad_query, None)
