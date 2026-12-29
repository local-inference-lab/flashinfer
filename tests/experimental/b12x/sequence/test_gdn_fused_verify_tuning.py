# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Tuning contract, cluster/SM legality, and CUDA parity tests for fused speculative verify."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from b12x.preparation import (
    CompileJob,
    DetectedDevice,
    DeviceIdentity,
    ParameterBinding,
    PreparationSession,
    PreparedCall,
    plan_compile_jobs,
)
from b12x.preparation._efficiency import AutotuneEffort
from b12x.preparation.catalog import get_tuning_contract
from b12x.sequence import gdn_decode, short_conv
from b12x.sequence.gdn_decode import _fused_verify as fused
from b12x.sequence.gdn_decode._tuning import (
    FUSED_VERIFY_TUNING,
    GdnQuery,
    KdaFusedVerifyConfig,
    KdaFusedVerifyQuery,
)

from ..conftest import require_b12x

_SM121 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
_SM120 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000")
_SM103 = DeviceIdentity("nvidia", (10, 3), 160, "Synthetic SM103")
_SM89 = DeviceIdentity("nvidia", (8, 9), 128, "Synthetic SM89")
_SM121_2SM = DeviceIdentity("nvidia", (12, 1), 2, "Synthetic 2-SM")
_SM121_3SM = DeviceIdentity("nvidia", (12, 1), 3, "Synthetic 3-SM")
_SM121_4SM = DeviceIdentity("nvidia", (12, 1), 4, "Synthetic 4-SM")


def _make_query(
    *,
    decay_mode: str,
    key_heads: int,
    value_heads: int,
    max_seqs: int = 1,
    window: int = 4,
    block_v: int = 32,
    effort: AutotuneEffort = AutotuneEffort.DEFAULT,
) -> KdaFusedVerifyQuery:
    channels = (2 * key_heads + value_heads) * 128
    gdn_q = GdnQuery(
        gate_activation="sigmoid" if decay_mode == "kda" else "silu",
        qk_l2norm=True,
        state_dtype="float32",
        key_heads=key_heads,
        value_heads=value_heads,
        max_seqs=max_seqs,
        max_tokens=max_seqs * window,
        state_index_columns=window,
        max_state_slots=max_seqs + 2,
        null_state_index=0,
        decay_mode=decay_mode,
        a_log_dtype="float32",
        dt_bias_dtype="float32",
        norm_weight_dtype="bfloat16",
        state_indices_dtype="int64",
        recover_speculative_state=(decay_mode == "kda"),
    )
    return KdaFusedVerifyQuery(
        query_payload=tuple(sorted(gdn_q.to_dict().items())),
        cq_payload=(("channels", channels), ("max_seqs", max_seqs)),
        block_v=block_v,
        conv_strides=(3 + window - 1, 1),
        weight_dtype="bfloat16",
        norm_dtype="bfloat16",
        decay_mode=decay_mode,
        round_normalized=(decay_mode == "scalar_gdn"),
        record_width=window if decay_mode == "scalar_gdn" else 0,
        autotune_effort=effort.value,
    )


def test_fused_verify_tuning_contract_registration_and_knobs() -> None:
    assert (
        get_tuning_contract("sequence.gdn_decode", variant="fused_verify")
        is FUSED_VERIFY_TUNING
    )
    assert FUSED_VERIFY_TUNING.component_id == "sequence.kda_fused_verify"
    assert FUSED_VERIFY_TUNING.query_schema_version == 23
    assert FUSED_VERIFY_TUNING.config_schema_version == 23
    assert FUSED_VERIFY_TUNING.candidate_contract_version == 1
    assert isinstance(FUSED_VERIFY_TUNING.source_fingerprint, str)
    assert len(FUSED_VERIFY_TUNING.source_fingerprint) == 64

    knobs = {k.name: k for k in FUSED_VERIFY_TUNING.knobs}
    assert set(knobs) == {"block_v", "rows_per_thread", "use_pdl"}
    assert all(k.binding is ParameterBinding.COMPILE for k in knobs.values())


def test_parallel_scalar_gdn_defaults_and_search_spaces() -> None:
    q_b1 = _make_query(decay_mode="scalar_gdn", key_heads=2, value_heads=6, max_seqs=1)
    q_b4 = _make_query(decay_mode="scalar_gdn", key_heads=2, value_heads=6, max_seqs=4)

    for dev in (_SM121, _SM120, _SM103, None):
        assert FUSED_VERIFY_TUNING.default_config(q_b1, dev) == KdaFusedVerifyConfig(
            block_v=32, rows_per_thread=1, use_pdl=True
        )
        assert FUSED_VERIFY_TUNING.default_config(q_b4, dev) == KdaFusedVerifyConfig(
            block_v=128, rows_per_thread=4, use_pdl=True
        )

    assert FUSED_VERIFY_TUNING.default_config(q_b1, _SM89) == KdaFusedVerifyConfig(
        block_v=128, rows_per_thread=4, use_pdl=False
    )
    assert FUSED_VERIFY_TUNING.default_config(q_b1, _SM121_3SM) == KdaFusedVerifyConfig(
        block_v=128, rows_per_thread=4, use_pdl=True
    )

    off_cands = {
        cfg
        for _, cfg in FUSED_VERIFY_TUNING.eligible_plan(
            replace(q_b4, autotune_effort=AutotuneEffort.OFF.value), _SM121
        ).candidates
    }
    assert off_cands == {FUSED_VERIFY_TUNING.default_config(q_b4, _SM121)}

    def_cands = {
        cfg for _, cfg in FUSED_VERIFY_TUNING.eligible_plan(q_b4, _SM121).candidates
    }
    assert FUSED_VERIFY_TUNING.default_config(q_b4, _SM121) in def_cands
    assert def_cands == {
        KdaFusedVerifyConfig(block_v=32, rows_per_thread=1, use_pdl=True),
        KdaFusedVerifyConfig(block_v=128, rows_per_thread=2, use_pdl=True),
        KdaFusedVerifyConfig(block_v=128, rows_per_thread=4, use_pdl=True),
    }

    audit_cands = {
        cfg
        for _, cfg in FUSED_VERIFY_TUNING.eligible_plan(
            replace(q_b4, autotune_effort=AutotuneEffort.AUDIT.value), _SM121
        ).candidates
    }
    assert def_cands.issubset(audit_cands)
    assert (
        KdaFusedVerifyConfig(block_v=64, rows_per_thread=1, use_pdl=True) in audit_cands
    )
    assert (
        KdaFusedVerifyConfig(block_v=64, rows_per_thread=2, use_pdl=False)
        in audit_cands
    )
    assert (
        KdaFusedVerifyConfig(block_v=64, rows_per_thread=4, use_pdl=True) in audit_cands
    )
    assert (
        KdaFusedVerifyConfig(block_v=128, rows_per_thread=8, use_pdl=False)
        in audit_cands
    )
    assert all(not (c.block_v == 128 and c.rows_per_thread == 1) for c in audit_cands)


def test_parallel_scalar_gdn_sm_and_cluster_legality_guards() -> None:
    q = _make_query(decay_mode="scalar_gdn", key_heads=2, value_heads=6, max_seqs=2)

    sm89_cands = {
        cfg for _, cfg in FUSED_VERIFY_TUNING.eligible_plan(q, _SM89).candidates
    }
    assert all(c.block_v == 128 and not c.use_pdl for c in sm89_cands)

    sm2_audit = {
        cfg
        for _, cfg in FUSED_VERIFY_TUNING.eligible_plan(
            replace(q, autotune_effort=AutotuneEffort.AUDIT.value), _SM121_2SM
        ).candidates
    }
    assert {c.block_v for c in sm2_audit} == {64, 128}
    sm2_default = {
        cfg for _, cfg in FUSED_VERIFY_TUNING.eligible_plan(q, _SM121_2SM).candidates
    }
    assert {c.block_v for c in sm2_default} == {128}

    with pytest.raises(ValueError, match="compute capability >= 9.0"):
        FUSED_VERIFY_TUNING.validate_config(
            q, KdaFusedVerifyConfig(block_v=64, rows_per_thread=2, use_pdl=False), _SM89
        )
    with pytest.raises(ValueError, match="compute capability >= 9.0"):
        FUSED_VERIFY_TUNING.validate_config(
            q, KdaFusedVerifyConfig(block_v=128, rows_per_thread=4, use_pdl=True), _SM89
        )
    with pytest.raises(ValueError, match="exceeds SM count"):
        FUSED_VERIFY_TUNING.validate_config(
            q,
            KdaFusedVerifyConfig(block_v=32, rows_per_thread=1, use_pdl=True),
            _SM121_2SM,
        )
    with pytest.raises(ValueError, match="invalid parallel scalar-GDN"):
        FUSED_VERIFY_TUNING.validate_config(
            q,
            KdaFusedVerifyConfig(block_v=128, rows_per_thread=1, use_pdl=True),
            _SM121,
        )


@pytest.mark.parametrize("decay_mode", ["kda", "scalar_gdn"])
def test_kda_and_equal_head_scalar_gdn_search_and_validation(decay_mode: str) -> None:
    q = _make_query(decay_mode=decay_mode, key_heads=4, value_heads=4, max_seqs=2)
    default_cfg = FUSED_VERIFY_TUNING.default_config(q, _SM121)
    assert default_cfg == KdaFusedVerifyConfig(
        block_v=32, rows_per_thread=1, use_pdl=False
    )

    default_cands = {
        cfg for _, cfg in FUSED_VERIFY_TUNING.eligible_plan(q, _SM121).candidates
    }
    assert default_cands == {
        KdaFusedVerifyConfig(block_v=32, rows_per_thread=1, use_pdl=False)
    }

    audit_cands = {
        cfg
        for _, cfg in FUSED_VERIFY_TUNING.eligible_plan(
            replace(q, autotune_effort=AutotuneEffort.AUDIT.value), _SM121
        ).candidates
    }
    assert audit_cands == {
        KdaFusedVerifyConfig(block_v=16, rows_per_thread=1, use_pdl=False),
        KdaFusedVerifyConfig(block_v=32, rows_per_thread=1, use_pdl=False),
    }

    cands_4sm = {
        cfg
        for _, cfg in FUSED_VERIFY_TUNING.eligible_plan(
            replace(q, autotune_effort=AutotuneEffort.AUDIT.value), _SM121_4SM
        ).candidates
    }
    assert cands_4sm == {
        KdaFusedVerifyConfig(block_v=32, rows_per_thread=1, use_pdl=False)
    }

    # Query with block_v=16 cleanly falls back to block_v=32 on 4-SM devices.
    q_bv16 = _make_query(
        decay_mode=decay_mode, key_heads=4, value_heads=4, max_seqs=2, block_v=16
    )
    cfg_4sm = FUSED_VERIFY_TUNING.default_config(q_bv16, _SM121_4SM)
    assert cfg_4sm == KdaFusedVerifyConfig(block_v=32, rows_per_thread=1, use_pdl=False)
    FUSED_VERIFY_TUNING.validate_config(q_bv16, cfg_4sm, _SM121_4SM)
    assert {
        cfg
        for _, cfg in FUSED_VERIFY_TUNING.eligible_plan(q_bv16, _SM121_4SM).candidates
    } == {cfg_4sm}

    # Non-parallel KDA and equal-head scalar-GDN require compute capability >= 9.0
    # and at least 4 SMs (unconditional 4-CTA / 8-CTA cluster launch).
    q_off = replace(q, autotune_effort=AutotuneEffort.OFF.value)
    with pytest.raises(ValueError, match="compute capability >= 9.0"):
        FUSED_VERIFY_TUNING.configure(q, device=_SM89)
    with pytest.raises(ValueError, match="compute capability >= 9.0"):
        FUSED_VERIFY_TUNING.parameter_space(q_off, _SM89)
    with pytest.raises(ValueError, match="compute capability >= 9.0"):
        FUSED_VERIFY_TUNING.validate_config(
            q,
            KdaFusedVerifyConfig(block_v=32, rows_per_thread=1, use_pdl=False),
            _SM89,
        )
    for low_sm_dev in (_SM121_2SM, _SM121_3SM):
        with pytest.raises(ValueError, match="at least 4 SMs"):
            FUSED_VERIFY_TUNING.configure(q, device=low_sm_dev)
        with pytest.raises(ValueError, match="at least 4 SMs"):
            FUSED_VERIFY_TUNING.eligible_plan(q, low_sm_dev)
        with pytest.raises(ValueError, match="at least 4 SMs"):
            FUSED_VERIFY_TUNING.parameter_space(q_off, low_sm_dev)

    # Unhashable non-string autotune_effort raises ValueError cleanly.
    with pytest.raises(ValueError, match="autotune_effort"):
        FUSED_VERIFY_TUNING.validate_query(replace(q, autotune_effort=[]), _SM121)

    with pytest.raises(ValueError, match="16 or 32"):
        FUSED_VERIFY_TUNING.validate_config(
            q,
            KdaFusedVerifyConfig(block_v=64, rows_per_thread=1, use_pdl=False),
            _SM121,
        )
    with pytest.raises(ValueError, match="rows_per_thread=1"):
        FUSED_VERIFY_TUNING.validate_config(
            q,
            KdaFusedVerifyConfig(block_v=32, rows_per_thread=2, use_pdl=False),
            _SM121,
        )
    with pytest.raises(ValueError, match="rows_per_thread=1"):
        FUSED_VERIFY_TUNING.validate_config(
            q, KdaFusedVerifyConfig(block_v=32, rows_per_thread=1, use_pdl=True), _SM121
        )


def test_compile_jobs_carry_tuned_config_and_preserve_ordinal_arg() -> None:
    kh, vh, seqs, window = 2, 6, 2, 4
    tokens = seqs * window
    slots = seqs + 2
    channels = (2 * kh + vh) * 128
    conv_state = torch.empty((slots, channels, 3 + window - 1), dtype=torch.bfloat16)
    conv_weight = torch.empty((channels, 4), dtype=torch.bfloat16)
    norm_weight = torch.empty((128,), dtype=torch.bfloat16)
    conv_plan = short_conv.plan(
        short_conv.Caps(
            device=torch.device("cpu"),
            mode="decode",
            channels=channels,
            kernel_size=4,
            max_tokens=tokens,
            max_seqs=seqs,
            max_state_slots=slots,
            max_speculative_tokens=window - 1,
        ),
        invocation=short_conv.invocation_from_tensors(
            x=torch.empty((tokens, channels), dtype=torch.bfloat16),
            conv_weight=conv_weight,
            query_start_loc=torch.zeros((seqs + 1,), dtype=torch.int32),
            state_slot_ids=torch.zeros((seqs,), dtype=torch.int64),
            state_is_fresh=torch.zeros((seqs,), dtype=torch.bool),
            num_accepted_tokens=torch.ones((seqs,), dtype=torch.int32),
            num_seqs=torch.zeros((1,), dtype=torch.int32),
            num_tokens=torch.zeros((1,), dtype=torch.int32),
            conv_state=conv_state,
            out=torch.empty((tokens, channels), dtype=torch.bfloat16),
        ),
    )
    gdn_q = GdnQuery(
        gate_activation="silu",
        qk_l2norm=True,
        state_dtype="float32",
        key_heads=kh,
        value_heads=vh,
        max_seqs=seqs,
        max_tokens=tokens,
        state_index_columns=window,
        max_state_slots=slots,
        null_state_index=0,
        a_log_dtype="float32",
        dt_bias_dtype="float32",
        norm_weight_dtype="bfloat16",
        state_indices_dtype="int64",
    )
    plan = gdn_decode.plan_kda_fused_verify(
        gdn_q,
        conv_plan,
        conv_weight=conv_weight,
        norm_weight=norm_weight,
        conv_state=conv_state,
        decay_mode="scalar_gdn",
        round_normalized=True,
        record_width=window,
    )
    cfg64 = KdaFusedVerifyConfig(block_v=64, rows_per_thread=2, use_pdl=False)
    (job,) = plan_compile_jobs(plan, cfg64, DetectedDevice(0, _SM121))
    assert job.args[-1] == CompileJob.DEVICE_ORDINAL
    kw = dict(job.kwargs)
    assert kw["tuned_block_v"] == 64
    assert kw["rows_per_thread"] == 2
    assert kw["use_pdl"] is False


def test_query_encoding_and_declaration_key_distinguish_autotune_effort() -> None:
    from b12x.preparation.session import _declaration_key

    q_off = _make_query(
        decay_mode="scalar_gdn",
        key_heads=2,
        value_heads=6,
        max_seqs=1,
        effort=AutotuneEffort.OFF,
    )
    q_default = _make_query(
        decay_mode="scalar_gdn",
        key_heads=2,
        value_heads=6,
        max_seqs=1,
        effort=AutotuneEffort.DEFAULT,
    )
    q_audit = _make_query(
        decay_mode="scalar_gdn",
        key_heads=2,
        value_heads=6,
        max_seqs=1,
        effort=AutotuneEffort.AUDIT,
    )
    assert "autotune_effort" in FUSED_VERIFY_TUNING.query_fields
    enc_off = FUSED_VERIFY_TUNING.encode_query(q_off)
    enc_default = FUSED_VERIFY_TUNING.encode_query(q_default)
    enc_audit = FUSED_VERIFY_TUNING.encode_query(q_audit)
    assert enc_off["autotune_effort"] == "off"
    assert enc_default["autotune_effort"] == "default"
    assert enc_audit["autotune_effort"] == "audit"
    assert (
        len({tuple(sorted(e.items())) for e in (enc_off, enc_default, enc_audit)}) == 3
    )

    from b12x.preparation import MemoryRequirements, Plan

    plans = [
        Plan(
            contract=FUSED_VERIFY_TUNING,
            query=q,
            _compile_jobs=lambda c, d: (),
            _memory_requirements=lambda c, d: MemoryRequirements(),
            _materialize=lambda s, d: s.config,
        )
        for q in (q_off, q_default, q_audit)
    ]
    assert len({_declaration_key(p) for p in plans}) == 3


def test_prepared_state_fast_path_rejects_mismatched_device() -> None:
    q = _make_query(decay_mode="scalar_gdn", key_heads=2, value_heads=6, max_seqs=1)
    state = fused._PreparedKdaFusedVerifyState(
        query=q,
        launch=object(),
        device=torch.device("cuda", 1),
        config=KdaFusedVerifyConfig(block_v=128, rows_per_thread=4, use_pdl=True),
    )
    binding = SimpleNamespace(output=SimpleNamespace(device=torch.device("cuda", 0)))
    conv = SimpleNamespace()
    with pytest.raises(ValueError, match="differs from"):
        fused._prepare_scalar_gdn(binding, conv, plan=state)


def test_kda_prepared_state_fast_path_rejects_mismatched_device_and_mode(
    monkeypatch,
) -> None:
    from b12x.preparation import types as prep_types

    kh, seqs, window, slots = 1, 1, 4, 3
    tokens = seqs * window
    channels = 3 * kh * 128
    bf16 = lambda *shape: torch.empty(shape, dtype=torch.bfloat16)
    binding = SimpleNamespace(
        plan=object(),
        mixed_qkv=bf16(tokens, channels),
        raw_g=bf16(tokens, kh, 128),
        raw_beta=bf16(tokens, kh),
        z=bf16(tokens, kh, 128),
        A_log=torch.zeros(kh),
        dt_bias=torch.zeros(kh, 128),
        norm_weight=bf16(128),
        recurrent_state=torch.zeros(slots, kh, 128, 128),
        query_start_loc=torch.tensor([0, tokens], dtype=torch.int32),
        num_accepted_tokens=torch.ones(seqs, dtype=torch.int32),
        state_indices=torch.ones((seqs, window), dtype=torch.int32),
        num_seqs=torch.ones(1, dtype=torch.int32),
        num_tokens=torch.tensor([tokens], dtype=torch.int32),
        output=bf16(tokens, kh, 128),
        correction_cache=torch.empty(slots, kh, window, 128),
        kg_cache=bf16(slots, kh, window, 256),
    )
    conv = SimpleNamespace(
        plan=object(),
        x=bf16(tokens, channels),
        conv_weight=bf16(channels, 4),
        query_start_loc=binding.query_start_loc,
        state_slot_ids=torch.ones(seqs, dtype=torch.int64),
        state_is_fresh=torch.zeros(seqs, dtype=torch.bool),
        num_accepted_tokens=binding.num_accepted_tokens,
        num_seqs=binding.num_seqs,
        num_tokens=binding.num_tokens,
        conv_state=bf16(slots, channels, 6),
        out=binding.mixed_qkv,
        conv_bias=None,
    )
    from b12x.sequence.gdn_decode._preparation import _kda_strides
    from b12x.sequence.short_conv._tuning import ShortConvQuery

    gdn_q = GdnQuery(
        gate_activation="sigmoid",
        qk_l2norm=True,
        state_dtype="float32",
        key_heads=kh,
        value_heads=kh,
        max_seqs=seqs,
        max_tokens=tokens,
        max_state_slots=slots,
        state_index_columns=window,
        null_state_index=0,
        recover_speculative_state=True,
        kda_strides=_kda_strides(
            binding.mixed_qkv,
            binding.raw_g,
            binding.raw_beta,
            binding.dt_bias,
            binding.recurrent_state,
            binding.output,
        ),
    )
    cq = ShortConvQuery(
        mode="decode",
        channels=channels,
        kernel_size=4,
        dilation=1,
        max_tokens=tokens,
        max_seqs=seqs,
        max_state_slots=slots,
        max_speculative_tokens=window - 1,
    )
    prepared_map = {
        id(binding.plan): SimpleNamespace(
            query=gdn_q, layout=SimpleNamespace(recurrent_block_v=32)
        ),
        id(conv.plan): SimpleNamespace(query=cq),
    }
    monkeypatch.setattr(
        prep_types, "require_prepared", lambda plan, *_args: prepared_map[id(plan)]
    )

    kda_q = _make_query(decay_mode="kda", key_heads=kh, value_heads=kh, max_seqs=seqs)
    wrong_dev_state = fused._PreparedKdaFusedVerifyState(
        query=kda_q,
        launch=object(),
        device=torch.device("cuda", 1),
        config=KdaFusedVerifyConfig(block_v=32, rows_per_thread=1, use_pdl=False),
    )
    with pytest.raises(ValueError, match="differs from"):
        fused.prepare(binding, conv, decay_mode="kda", plan=wrong_dev_state)

    wrong_mode_q = _make_query(
        decay_mode="scalar_gdn", key_heads=kh, value_heads=kh, max_seqs=seqs
    )
    wrong_mode_state = fused._PreparedKdaFusedVerifyState(
        query=wrong_mode_q,
        launch=object(),
        device=torch.device("cpu"),
        config=KdaFusedVerifyConfig(block_v=32, rows_per_thread=1, use_pdl=False),
    )
    with pytest.raises(ValueError, match="not kda"):
        fused.prepare(binding, conv, decay_mode="kda", plan=wrong_mode_state)


def test_materialize_records_effective_config_after_cluster_or_pdl_fallback(
    monkeypatch,
) -> None:
    kh, vh, seqs, window = 2, 6, 1, 4
    tokens = seqs * window
    slots = seqs + 2
    channels = (2 * kh + vh) * 128
    conv_state = torch.empty((slots, channels, 3 + window - 1), dtype=torch.bfloat16)
    conv_weight = torch.empty((channels, 4), dtype=torch.bfloat16)
    norm_weight = torch.empty((128,), dtype=torch.bfloat16)
    conv_plan = short_conv.plan(
        short_conv.Caps(
            device=torch.device("cpu"),
            mode="decode",
            channels=channels,
            kernel_size=4,
            max_tokens=tokens,
            max_seqs=seqs,
            max_state_slots=slots,
            max_speculative_tokens=window - 1,
        ),
        invocation=short_conv.invocation_from_tensors(
            x=torch.empty((tokens, channels), dtype=torch.bfloat16),
            conv_weight=conv_weight,
            query_start_loc=torch.zeros((seqs + 1,), dtype=torch.int32),
            state_slot_ids=torch.zeros((seqs,), dtype=torch.int64),
            state_is_fresh=torch.zeros((seqs,), dtype=torch.bool),
            num_accepted_tokens=torch.ones((seqs,), dtype=torch.int32),
            num_seqs=torch.zeros((1,), dtype=torch.int32),
            num_tokens=torch.zeros((1,), dtype=torch.int32),
            conv_state=conv_state,
            out=torch.empty((tokens, channels), dtype=torch.bfloat16),
        ),
    )
    gdn_q = GdnQuery(
        gate_activation="silu",
        qk_l2norm=True,
        state_dtype="float32",
        key_heads=kh,
        value_heads=vh,
        max_seqs=seqs,
        max_tokens=tokens,
        state_index_columns=window,
        max_state_slots=slots,
        null_state_index=0,
        a_log_dtype="float32",
        dt_bias_dtype="float32",
        norm_weight_dtype="bfloat16",
        state_indices_dtype="int64",
    )
    monkeypatch.setattr(
        fused,
        "_compile_fused_verify",
        lambda *args, **kwargs: fused._ScalarGdnParallelLaunches(
            qk=object(), v=object(), block_v=128
        ),
    )
    monkeypatch.setattr(fused, "get_sm_version", lambda _ord: 89)
    monkeypatch.setattr(
        fused, "_parallel_scalar_gdn_cluster_supported", lambda _ord: False
    )
    monkeypatch.setattr(
        "b12x._lib.compile_plan.load_programs", lambda *_args, **_kwargs: None
    )
    monkeypatch.setattr(
        "b12x._lib.compile_plan.attach_programs", lambda obj, *_args: obj
    )
    plan = gdn_decode.plan_kda_fused_verify(
        gdn_q,
        conv_plan,
        conv_weight=conv_weight,
        norm_weight=norm_weight,
        conv_state=conv_state,
        decay_mode="scalar_gdn",
        round_normalized=True,
        record_width=window,
    )
    requested = KdaFusedVerifyConfig(block_v=32, rows_per_thread=1, use_pdl=True)
    state = plan._materialize(
        SimpleNamespace(config=requested), DetectedDevice(0, _SM89)
    )
    assert state.config == KdaFusedVerifyConfig(
        block_v=128, rows_per_thread=4, use_pdl=False
    )


def _build_parallel_scalar_gdn_fixture(
    device: torch.device,
    *,
    kh: int = 2,
    vh: int = 6,
    seqs: int = 2,
    window: int = 4,
):
    torch.manual_seed(20261228)
    spec = window - 1
    tokens = seqs * window
    slots = seqs + 2
    channels = (2 * kh + vh) * 128

    x = (torch.randn(tokens, channels, device=device) * 0.2).to(torch.bfloat16)
    conv_weight = (torch.randn(channels, 4, device=device) * 0.2).to(torch.bfloat16)
    conv_state_init = (torch.randn(slots, channels, 3 + spec, device=device) * 0.2).to(
        torch.bfloat16
    )
    conv_slots = torch.arange(1, seqs + 1, dtype=torch.int64, device=device)
    fresh = torch.zeros(seqs, dtype=torch.bool, device=device)
    accepted = torch.full((seqs,), 2, dtype=torch.int32, device=device)
    starts = torch.arange(0, tokens + 1, window, dtype=torch.int32, device=device)
    num_seqs = torch.tensor([seqs], dtype=torch.int32, device=device)
    num_tokens = torch.tensor([tokens], dtype=torch.int32, device=device)

    a = (torch.randn(tokens, vh, device=device) * 0.2).to(torch.bfloat16)
    b = (torch.randn(tokens, vh, device=device) * 0.2).to(torch.bfloat16)
    z = (torch.randn(tokens, vh, 128, device=device) * 0.2).to(torch.bfloat16)
    A_log = torch.randn(vh, dtype=torch.float32, device=device) * 0.1
    dt_bias = torch.randn(vh, dtype=torch.float32, device=device) * 0.1
    norm_weight = (torch.randn(128, device=device) * 0.2 + 1.0).to(torch.bfloat16)
    recurrent_state = (
        torch.randn(slots, vh, 128, 128, dtype=torch.float32, device=device) * 0.1
    )
    state_indices = torch.zeros((seqs, window), dtype=torch.int64, device=device)
    state_indices[:, 0] = torch.arange(1, seqs + 1, dtype=torch.int64, device=device)

    conv_caps = short_conv.Caps(
        device=device,
        mode="decode",
        channels=channels,
        kernel_size=4,
        max_tokens=tokens,
        max_seqs=seqs,
        max_state_slots=slots,
        max_speculative_tokens=spec,
    )
    conv_plan = short_conv.plan(
        conv_caps,
        invocation=short_conv.invocation_from_tensors(
            x=x,
            conv_weight=conv_weight,
            query_start_loc=starts,
            state_slot_ids=conv_slots,
            state_is_fresh=fresh,
            num_accepted_tokens=accepted,
            num_seqs=num_seqs,
            num_tokens=num_tokens,
            conv_state=conv_state_init,
            out=torch.empty_like(x),
        ),
    )
    gdn_query = GdnQuery(
        gate_activation="silu",
        qk_l2norm=True,
        state_dtype="float32",
        key_heads=kh,
        value_heads=vh,
        max_seqs=seqs,
        max_tokens=tokens,
        state_index_columns=window,
        max_state_slots=slots,
        null_state_index=0,
        a_log_dtype="float32",
        dt_bias_dtype="float32",
        norm_weight_dtype="bfloat16",
        state_indices_dtype="int64",
    )

    def make_buffers():
        conv_state = conv_state_init.clone()
        output = torch.empty((tokens, vh, 128), dtype=torch.bfloat16, device=device)
        delta_cache = torch.zeros(
            (seqs, vh, window, 128), dtype=torch.float32, device=device
        )
        keys_cache = torch.zeros(
            (seqs, kh, window, 128), dtype=torch.float32, device=device
        )
        decay_cache = torch.zeros(
            (seqs, vh, window), dtype=torch.float32, device=device
        )
        q_norm_scratch = torch.empty(
            (seqs, kh, window, 128), dtype=torch.float32, device=device
        )
        binding = SimpleNamespace(
            query=gdn_query,
            a=a,
            b=b,
            z=z,
            A_log=A_log,
            dt_bias=dt_bias,
            norm_weight=norm_weight,
            recurrent_state=recurrent_state,
            query_start_loc=starts,
            num_accepted_tokens=accepted,
            state_indices=state_indices,
            num_seqs=num_seqs,
            num_tokens=num_tokens,
            output=output,
            delta_cache=delta_cache,
            keys_cache=keys_cache,
            decay_cache=decay_cache,
            q_norm_scratch=q_norm_scratch,
        )
        conv = SimpleNamespace(
            query=conv_plan.query,
            x=x,
            conv_weight=conv_weight,
            state_slot_ids=conv_slots,
            state_is_fresh=fresh,
            num_accepted_tokens=accepted,
            conv_state=conv_state,
            query_start_loc=starts,
            num_seqs=num_seqs,
            num_tokens=num_tokens,
        )
        return binding, conv

    return gdn_query, conv_plan, conv_weight, norm_weight, conv_state_init, make_buffers


@pytest.mark.parametrize(
    "config",
    [
        KdaFusedVerifyConfig(block_v=32, rows_per_thread=1, use_pdl=True),
        KdaFusedVerifyConfig(block_v=64, rows_per_thread=1, use_pdl=True),
        KdaFusedVerifyConfig(block_v=64, rows_per_thread=2, use_pdl=True),
        KdaFusedVerifyConfig(block_v=64, rows_per_thread=2, use_pdl=False),
        KdaFusedVerifyConfig(block_v=128, rows_per_thread=2, use_pdl=True),
        KdaFusedVerifyConfig(block_v=128, rows_per_thread=4, use_pdl=False),
    ],
)
@torch.inference_mode()
def test_parallel_scalar_gdn_tuned_configs_bitwise_parity_and_cuda_graph(
    config: KdaFusedVerifyConfig,
) -> None:
    device = require_b12x()
    gdn_query, conv_plan, conv_weight, norm_weight, conv_state_init, make_buffers = (
        _build_parallel_scalar_gdn_fixture(device)
    )

    def run_config(cfg: KdaFusedVerifyConfig, *, capture_graph: bool):
        binding, conv = make_buffers()
        plan = gdn_decode.plan_kda_fused_verify(
            gdn_query,
            conv_plan,
            conv_weight=conv_weight,
            norm_weight=norm_weight,
            conv_state=conv.conv_state,
            decay_mode="scalar_gdn",
            round_normalized=True,
            record_width=gdn_query.state_index_columns,
            override=cfg,
        )
        session = PreparationSession(device=device, autotune=False, compile_workers=0)
        result = None
        try:
            result = session.prepare(
                (
                    plan.request(
                        name=f"fv-{cfg.block_v}-{cfg.rows_per_thread}-{cfg.use_pdl}",
                        prepare_call=lambda _state: PreparedCall(
                            run=lambda: None, output=binding.output
                        ),
                    ),
                )
            )
            session.freeze()
            prepared = fused.prepare_kda_fused_verify(
                binding,
                conv,
                plan=plan,
                decay_mode="scalar_gdn",
                round_normalized=True,
            )
            assert prepared._launch.block_v == cfg.block_v
            if capture_graph:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    fused.run_kda_fused_verify(prepared, scale=128**-0.5, eps=1e-6)
                conv.conv_state.copy_(conv_state_init)
                binding.output.zero_()
                binding.delta_cache.zero_()
                binding.keys_cache.zero_()
                binding.decay_cache.zero_()
                graph.replay()
            else:
                fused.run_kda_fused_verify(prepared, scale=128**-0.5, eps=1e-6)
            torch.cuda.synchronize(device)
            return (
                binding.output.clone(),
                conv.conv_state.clone(),
                binding.delta_cache.clone(),
                binding.keys_cache.clone(),
                binding.decay_cache.clone(),
            )
        finally:
            if result is not None:
                result.close()
            session.close()

    ref = run_config(
        KdaFusedVerifyConfig(block_v=128, rows_per_thread=4, use_pdl=True),
        capture_graph=False,
    )
    cand = run_config(config, capture_graph=True)
    for actual, expected in zip(cand, ref, strict=True):
        assert torch.equal(actual, expected)


@torch.inference_mode()
def test_parallel_scalar_gdn_preparation_session_autotune_selects_and_replays() -> None:
    device = require_b12x()
    gdn_query, conv_plan, conv_weight, norm_weight, conv_state_init, make_buffers = (
        _build_parallel_scalar_gdn_fixture(device)
    )
    binding, conv = make_buffers()
    plan = gdn_decode.plan_kda_fused_verify(
        gdn_query,
        conv_plan,
        conv_weight=conv_weight,
        norm_weight=norm_weight,
        conv_state=conv.conv_state,
        decay_mode="scalar_gdn",
        round_normalized=True,
        record_width=gdn_query.state_index_columns,
    )

    def make_call(state):
        prepared = fused.prepare_kda_fused_verify(
            binding,
            conv,
            plan=state,
            decay_mode="scalar_gdn",
            round_normalized=True,
        )
        return PreparedCall(
            run=lambda: fused.run_kda_fused_verify(prepared, scale=128**-0.5, eps=1e-6),
            output=binding.output,
            produce=nullcontext,
            owners=(prepared,),
        )

    session = PreparationSession(
        device=device,
        autotune=True,
        compile_workers=0,
        rounds=2,
        samples=3,
    )
    result = None
    try:
        result = session.prepare(
            (
                plan.request(
                    name="autotuned-scalar-gdn-fv",
                    prepare_call=make_call,
                    benchmark_call=make_call,
                ),
            )
        )
        session.freeze()
        prepared = fused.prepare_kda_fused_verify(
            binding,
            conv,
            plan=plan,
            decay_mode="scalar_gdn",
            round_normalized=True,
        )
        conv.conv_state.copy_(conv_state_init)
        binding.output.zero_()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fused.run_kda_fused_verify(prepared, scale=128**-0.5, eps=1e-6)
        conv.conv_state.copy_(conv_state_init)
        binding.output.zero_()
        graph.replay()
        torch.cuda.synchronize(device)
        assert bool(torch.isfinite(binding.output).all())
    finally:
        if result is not None:
            result.close()
        session.close()
