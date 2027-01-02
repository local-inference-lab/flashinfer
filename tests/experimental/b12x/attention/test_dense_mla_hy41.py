"""CPU-only validation of Hy4.1 dense_mla geometry, sliding window, and sink.

Covers the BF16 576/512 absorbed record (1152-byte FP16 record widened to
BF16: 512 latent noPE + 64 RoPE), the 512-token causal sliding window, and
the per-head learned attention sink in the CPU planner, ABI, layout, and
reference arithmetic. No CUDA tensors are created.
"""

from __future__ import annotations

import math

import pytest
import torch

from types import SimpleNamespace

from b12x.attention import dense_mla
from b12x.attention.dense_mla._layout import make_smem_layout
from b12x.attention.dense_mla._preparation import (
    _canonical_invocation,
    _validate_abi,
)
from b12x.attention.dense_mla._tuning import DenseMlaQuery, TUNING

HEADS = 32
QK_DIM = 576  # 512 latent noPE + 64 RoPE
VALUE_DIM = 512
WINDOW = 512
SM_SCALE = 192**-0.5


def _caps(**overrides):
    values = dict(
        device="cpu",
        mode="decode",
        kv_dtype=torch.bfloat16,
        num_q_heads=HEADS,
        page_size=1,
        max_total_q=4,
        max_batch=4,
        max_cache_tokens=WINDOW,
        max_page_table_width=WINDOW,
        num_cache_pages=WINDOW,
        head_dim=QK_DIM,
        v_head_dim=VALUE_DIM,
        physical_record_width=QK_DIM,
        window_size=WINDOW,
    )
    values.update(overrides)
    return dense_mla.Caps(**values)


def test_hy41_bf16_record_caps_and_layout():
    caps = _caps()
    assert (caps.head_dim, caps.v_head_dim, caps.window_size) == (
        QK_DIM,
        VALUE_DIM,
        WINDOW,
    )
    assert caps.physical_record_width == 576
    # The BF16 576-wide record is 1152 bytes; the extra 16-byte stride keeps
    # rows bank-rotated and cp.async.bulk legal.
    layout = make_smem_layout(query_tile=1, fp8=False, qk_dim=QK_DIM)
    assert layout.record_bytes == 1152
    assert layout.record_stride_bytes == 1168
    assert layout.record_stride_bytes % 16 == 0
    assert layout.kv_stages == 1
    assert layout.total_bytes <= 101_376
    layout2 = make_smem_layout(query_tile=2, fp8=False, qk_dim=QK_DIM)
    assert layout2.total_bytes <= 101_376

    # Geometry allowlist unchanged for the neighbouring widths and still
    # fails closed for unsupported pairs.
    assert _caps(head_dim=576, v_head_dim=512).v_head_dim == VALUE_DIM
    wide = _caps(
        head_dim=1088,
        v_head_dim=1024,
        physical_record_width=1088,
        max_page_table_width=WINDOW,
        num_cache_pages=WINDOW,
        kv_dtype=torch.float8_e4m3fn,
    )
    assert wide.head_dim == 1088
    with pytest.raises(ValueError, match=r"\(576, 512\) and \(1088, 1024\)"):
        _caps(head_dim=576, v_head_dim=256)
    with pytest.raises(ValueError, match="physical_record_width must cover"):
        _caps(physical_record_width=512)


def test_hy41_window_and_sink_plan_abi():
    caps = _caps(window_size=WINDOW, attention_sink=True)
    declaration = dense_mla.plan(caps)
    assert declaration.query.attention_sink is True
    assert declaration.query.window_size == WINDOW
    assert declaration.query.qk_head_dim == QK_DIM
    assert declaration.query.v_head_dim == VALUE_DIM
    assert TUNING.query_fields >= {"attention_sink", "window_size"}

    # The canonical ABI round-trips through to_dict/from_dict.
    payload = declaration.query.to_dict()
    assert DenseMlaQuery.from_dict(payload) == declaration.query

    # Sink ABI is required exactly when Caps declares it.
    abi = _canonical_invocation(caps)["operands"]
    _validate_abi(caps, abi)
    assert tuple(abi["attention_sink_bias"]["shape"]) == (HEADS,)
    no_sink_caps = _caps(attention_sink=False)
    no_sink_abi = _canonical_invocation(no_sink_caps)["operands"]
    assert no_sink_abi["attention_sink_bias"] is None
    with pytest.raises(ValueError, match="attention_sink_bias ABI presence"):
        _validate_abi(caps, no_sink_abi)
    with pytest.raises(ValueError, match="attention_sink_bias ABI presence"):
        _validate_abi(no_sink_caps, abi)

    # A wrong-width sink descriptor fails closed.
    bad = dict(abi)
    bad["attention_sink_bias"] = {
        "shape": (HEADS - 1,),
        "strides": (1,),
        "dtype": "float32",
        "alignment": 16,
    }
    with pytest.raises(ValueError, match="attention_sink_bias ABI"):
        _validate_abi(caps, bad)


def _operands(rows: int, kv_len: int, sink: bool):
    # page_size=1: each page is one 576-wide BF16 record (1152 bytes).
    q = torch.randn(rows, HEADS, QK_DIM, dtype=torch.bfloat16)
    cache = torch.randn(kv_len, 1, QK_DIM, dtype=torch.bfloat16)
    output = torch.empty(rows, HEADS, VALUE_DIM, dtype=torch.bfloat16)
    page_table = torch.arange(kv_len, dtype=torch.int32).view(1, kv_len)
    cache_seqlens = torch.tensor([kv_len], dtype=torch.int32)
    cu_seqlens_q = torch.arange(rows + 1, dtype=torch.int32)
    sink_bias = torch.randn(HEADS, dtype=torch.float32) if sink else None
    return dict(
        q=q,
        kv_cache=cache,
        output=output,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
        attention_sink_bias=sink_bias,
    )


def _state(caps, max_splits: int = 1):
    declaration = dense_mla.plan(
        caps, override=dense_mla.DenseMlaConfig(max_splits=max_splits)
    )
    state = declaration._materialize(
        SimpleNamespace(config=dense_mla.DenseMlaConfig(max_splits=max_splits)), None
    )
    (spec,) = state.layout.scratch_specs()
    scratch = torch.empty(spec.shape, dtype=spec.dtype)
    return state, scratch


def test_hy41_bind_requires_and_validates_sink():
    caps = _caps(
        mode="extend",
        attention_sink=True,
        max_total_q=4,
        max_batch=1,
        max_cache_tokens=8,
        max_page_table_width=8,
        num_cache_pages=8,
    )
    state, scratch = _state(caps)
    ops = _operands(4, 8, sink=True)
    ops["cu_seqlens_q"] = torch.tensor([0, 4], dtype=torch.int32)
    binding = state.bind(scratch=scratch, **ops, sm_scale=SM_SCALE)
    assert (
        binding.attention_sink_bias.data_ptr() == ops["attention_sink_bias"].data_ptr()
    )
    torch.testing.assert_close(
        binding.attention_sink_bias, ops["attention_sink_bias"], rtol=0, atol=0
    )
    assert binding.scratch.attention_sink is True

    missing = dict(ops, attention_sink_bias=None)
    with pytest.raises(ValueError, match="attention_sink_bias ABI presence"):
        state.bind(scratch=scratch, **missing, sm_scale=SM_SCALE)

    wrong_dtype = dict(
        ops, attention_sink_bias=ops["attention_sink_bias"].to(torch.bfloat16)
    )
    with pytest.raises(ValueError, match="attention_sink_bias ABI"):
        state.bind(scratch=scratch, **wrong_dtype, sm_scale=SM_SCALE)

    wrong_shape = dict(ops, attention_sink_bias=ops["attention_sink_bias"][: HEADS - 1])
    with pytest.raises(ValueError, match="attention_sink_bias ABI"):
        state.bind(scratch=scratch, **wrong_shape, sm_scale=SM_SCALE)

    # A plan without a sink rejects an unexpected sink operand.
    plain_caps = _caps(
        mode="extend",
        attention_sink=False,
        max_total_q=4,
        max_batch=1,
        max_cache_tokens=8,
        max_page_table_width=8,
        num_cache_pages=8,
    )
    plain_state, plain_scratch = _state(plain_caps)
    with pytest.raises(ValueError, match="attention_sink_bias ABI presence"):
        plain_state.bind(scratch=plain_scratch, **ops, sm_scale=SM_SCALE)


def test_hy41_bind_accepts_1152_byte_stride_records():
    # physical_record_width 576 BF16 == 1152 bytes per record, page_size 1;
    # a page table of selected slot ids is the sparse-route trick.
    caps = _caps(
        mode="decode",
        attention_sink=True,
        max_total_q=2,
        max_batch=2,
        max_cache_tokens=16,
        max_page_table_width=16,
        num_cache_pages=16,
    )
    state, scratch = _state(caps)
    ops = _operands(2, 16, sink=True)
    # Two requests share the record pool.
    ops["page_table"] = ops["page_table"].repeat(2, 1)
    ops["cache_seqlens"] = torch.tensor([7, 16], dtype=torch.int32)
    ops["cu_seqlens_q"] = torch.tensor([0, 1, 2], dtype=torch.int32)
    binding = state.bind(scratch=scratch, **ops, sm_scale=SM_SCALE)
    assert binding.kv_cache.shape == (16, 1, QK_DIM)
    assert binding.attention_sink_bias.shape == (HEADS,)
    assert binding.q.shape == (2, HEADS, QK_DIM)
    assert binding.output.shape == (2, HEADS, VALUE_DIM)


def test_reference_window_and_sink_arithmetic():
    torch.manual_seed(20261227)
    rows = 4
    # A single request of q_len == kv_len right-aligns query row r at cache
    # position r, so causal row r sees positions 0..r and the window trims the
    # left bound to r - WINDOW + 1.
    kv_len = rows
    q = (torch.randn(rows, HEADS, QK_DIM) * 0.2).to(torch.bfloat16)
    cache = (torch.randn(1, kv_len, QK_DIM) * 0.2).to(torch.bfloat16)
    page_table = torch.arange(kv_len, dtype=torch.int32).view(1, kv_len)
    cache_seqlens = torch.tensor([kv_len], dtype=torch.int32)
    cu_seqlens_q = torch.tensor([0, rows], dtype=torch.int32)
    sink = torch.linspace(-3.0, 2.0, HEADS, dtype=torch.float32)

    out, lse = dense_mla.reference(
        q,
        cache,
        page_table,
        cache_seqlens,
        cu_seqlens_q,
        sm_scale=SM_SCALE,
        window_size=4,
        attention_sink_bias=sink,
    )
    # Independent formula: causal sliding window of 4, sink appended to logits,
    # dropped from probabilities, contributes a zero value vector.
    qf = q.float()
    records = cache[0].float()
    expected_out = torch.zeros(rows, HEADS, VALUE_DIM)
    expected_lse = torch.zeros(rows, HEADS)
    for row in range(rows):
        visible_end = row + 1
        visible_begin = max(0, visible_end - 4)
        key = records[visible_begin:visible_end]
        logits = (qf[row] @ key.t()) * SM_SCALE
        all_logits = torch.cat((logits, sink[:, None]), dim=1)
        probs = torch.softmax(all_logits, dim=1)[:, :-1]
        expected_out[row] = probs @ key[:, :VALUE_DIM]
        expected_lse[row] = torch.logsumexp(all_logits, dim=1)
    torch.testing.assert_close(
        out.float(), expected_out.to(torch.bfloat16).float(), rtol=2e-2, atol=2e-2
    )
    torch.testing.assert_close(lse, expected_lse, rtol=2e-5, atol=2e-5)

    # Without a sink the reference is the plain windowed causal softmax.
    out_nosink, lse_nosink = dense_mla.reference(
        q,
        cache,
        page_table,
        cache_seqlens,
        cu_seqlens_q,
        sm_scale=SM_SCALE,
        window_size=4,
    )
    for row in range(rows):
        key = records[max(0, row - 3) : row + 1]
        logits = (qf[row] @ key.t()) * SM_SCALE
        torch.testing.assert_close(
            lse_nosink[row], torch.logsumexp(logits, dim=1), rtol=2e-5, atol=2e-5
        )
    assert not torch.equal(out, out_nosink)


def test_reference_sink_empty_row_returns_zero_output_and_sink_lse():
    q = torch.randn(1, HEADS, QK_DIM, dtype=torch.bfloat16)
    cache = torch.randn(1, 1, QK_DIM, dtype=torch.bfloat16)
    page_table = torch.zeros(1, 1, dtype=torch.int32)
    cache_seqlens = torch.tensor([1], dtype=torch.int32)
    cu_seqlens_q = torch.tensor([0, 1], dtype=torch.int32)
    sink = torch.tensor(
        [math.log(3.0) + 0.5 * i for i in range(HEADS)], dtype=torch.float32
    )
    # Noncausal with an empty visible interval: causal=False sees all keys, so
    # exercise the empty row via a zero-width cache length.
    out, lse = dense_mla.reference(
        q,
        cache,
        page_table,
        torch.tensor([0], dtype=torch.int32),
        cu_seqlens_q,
        sm_scale=SM_SCALE,
        causal=False,
        attention_sink_bias=sink,
    )
    assert torch.count_nonzero(out) == 0
    torch.testing.assert_close(lse[0], sink, rtol=0, atol=1e-6)


def test_reference_rejects_bad_sink():
    q = torch.randn(1, HEADS, QK_DIM, dtype=torch.bfloat16)
    cache = torch.randn(1, 1, QK_DIM, dtype=torch.bfloat16)
    page_table = torch.zeros(1, 1, dtype=torch.int32)
    cache_seqlens = torch.tensor([1], dtype=torch.int32)
    cu_seqlens_q = torch.tensor([0, 1], dtype=torch.int32)
    with pytest.raises(TypeError, match="float32"):
        dense_mla.reference(
            q,
            cache,
            page_table,
            cache_seqlens,
            cu_seqlens_q,
            attention_sink_bias=torch.zeros(HEADS, dtype=torch.bfloat16),
        )
    with pytest.raises(ValueError, match="one logit per query head"):
        dense_mla.reference(
            q,
            cache,
            page_table,
            cache_seqlens,
            cu_seqlens_q,
            attention_sink_bias=torch.zeros(HEADS - 1, dtype=torch.float32),
        )


@pytest.mark.parametrize("sink", (False, True))
def test_hy41_compile_query_and_compile_dense_mla_sink(monkeypatch, tmp_path, sink):
    """Canonical compile query + FakeTensor compile_dense_mla work for both
    attention_sink=False and attention_sink=True (regression: KeyError on
    attention_sink_bias and dropped attention_sink flag).
    """
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required for FakeTensor compile path")
    from cutlass.cutlass_dsl import CuTeDSL
    import b12x._lib.compiler as b12x_comp
    from b12x._lib.compile_options import clear_options_cache
    from b12x.attention.dense_mla import _preparation as prep
    from b12x.attention.dense_mla._tuning import DenseMlaConfig as Cfg

    monkeypatch.setattr(CuTeDSL._get_dsl().envar, "arch", "sm_120a")
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(tmp_path))
    b12x_comp.clear_compile_cache()
    clear_options_cache()
    # Keep the scratch SM-count lookup order-independent: a cold process has
    # no active green context and _num_sm_cache is populated from device props.
    monkeypatch.setattr(
        "b12x.attention.dense_mla._scratch.get_active_sm_count",
        lambda _dev: 188,
    )
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev: SimpleNamespace(
            shared_memory_per_block_optin=101_376, multi_processor_count=188
        ),
    )

    caps = _caps(
        mode="decode",
        attention_sink=sink,
        max_total_q=2,
        max_batch=2,
        max_cache_tokens=128,
        max_page_table_width=128,
        num_cache_pages=4,
    )
    declaration = dense_mla.plan(caps)
    cfg = Cfg(max_splits=4)
    canon = prep._compile_query(declaration.query, cfg)
    assert canon.attention_sink is sink
    if sink:
        assert tuple(canon.abi["attention_sink_bias"]["shape"]) == (HEADS,)
        assert tuple(canon.abi["attention_sink_bias"]["strides"]) == (1,)
        assert canon.abi["attention_sink_bias"]["dtype"] == "float32"
    else:
        assert canon.abi["attention_sink_bias"] is None

    programs = prep.compile_dense_mla(
        TUNING.encode_query(canon),
        TUNING.encode_config(prep._compile_config(cfg)),
        0,
    )
    assert set(programs) >= {"forward", "merge"}
    b12x_comp.clear_compile_cache()
    clear_options_cache()


def test_hy41_scratch_caps_sink_mismatch_rejected():
    from b12x.attention.dense_mla._scratch import _scratch_matches_caps
    from b12x.attention.dense_mla._scratch import _dense_mla_scratch_layout

    caps = _caps(
        mode="extend",
        attention_sink=True,
        max_total_q=4,
        max_batch=1,
        max_cache_tokens=8,
        max_page_table_width=8,
        num_cache_pages=8,
    )
    state, scratch_tensor = _state(caps)
    layout = _dense_mla_scratch_layout(caps, num_splits=1)
    ops = _operands(4, 8, sink=True)
    ops["cu_seqlens_q"] = torch.tensor([0, 4], dtype=torch.int32)
    binding = state.bind(scratch=scratch_tensor, **ops, sm_scale=SM_SCALE)
    assert _scratch_matches_caps(binding.scratch, caps, layout)
    plain_caps = _caps(
        mode="extend",
        attention_sink=False,
        max_total_q=4,
        max_batch=1,
        max_cache_tokens=8,
        max_page_table_width=8,
        num_cache_pages=8,
    )
    assert not _scratch_matches_caps(binding.scratch, plain_caps, layout)


def test_hy41_bind_sink_autograd_and_alignment_contracts():
    caps = _caps(
        mode="extend",
        attention_sink=True,
        max_total_q=4,
        max_batch=1,
        max_cache_tokens=8,
        max_page_table_width=8,
        num_cache_pages=8,
    )
    state, scratch = _state(caps)
    ops = _operands(4, 8, sink=True)
    ops["cu_seqlens_q"] = torch.tensor([0, 4], dtype=torch.int32)

    bad_grad = torch.randn(HEADS, dtype=torch.float32, requires_grad=True)
    with torch.enable_grad():
        with pytest.raises(RuntimeError, match="attention_sink_bias"):
            state.bind(
                scratch=scratch,
                **dict(ops, attention_sink_bias=bad_grad),
                sm_scale=SM_SCALE,
            )

    with pytest.raises(TypeError, match="torch.Tensor"):
        state.layout.bind(
            scratch=scratch,
            **dict(ops, attention_sink_bias=[0.0] * HEADS),
            sm_scale=SM_SCALE,
        )

    misaligned_buf = bytearray(HEADS * 4 + 8)
    misaligned = torch.frombuffer(
        misaligned_buf, dtype=torch.float32, count=HEADS, offset=2
    )
    assert misaligned.data_ptr() % 4 != 0
    with pytest.raises(ValueError, match="4-byte aligned"):
        state.layout.bind(
            scratch=scratch,
            **dict(ops, attention_sink_bias=misaligned),
            sm_scale=SM_SCALE,
        )
