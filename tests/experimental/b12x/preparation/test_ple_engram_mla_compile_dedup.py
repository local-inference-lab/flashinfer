"""CPU CompileJob dedup and SM12x CUDA parity tests for PLE, Engram, and MLA reduce-norm."""

from __future__ import annotations

from contextlib import nullcontext
import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from b12x.preparation import (
    DeviceIdentity,
    FrozenMapping,
    PreparationSession,
    PreparedCall,
)
from b12x.quantization import mla_norm_mxfp8
from b12x.quantization.mla_norm_mxfp8 import _reduce_norm as rn
from b12x.sequence import engram, ple
from b12x.sequence.engram import _preparation as engram_prep
from b12x.sequence.engram.geometry import build_geometry
from b12x.sequence.engram.reference import hash_reference
from b12x.sequence.ple import _preparation as ple_prep
from b12x.sequence.ple._tuning import PleQuery, TUNING as PLE_TUNING
from b12x.sequence.ple.reference import ple_projected_packed_reference


def _sm121_device() -> SimpleNamespace:
    return SimpleNamespace(
        ordinal=0,
        identity=DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10"),
    )


def _ple_caps(
    *,
    mode: str = "decode",
    max_tokens: int = 8,
    max_seqs: int = 2,
    max_state_slots: int = 4,
    max_speculative_tokens: int = 3,
    streams: int = 4,
    hidden_size: int = 64,
    kernel_size: int = 4,
    dilation: int = 2,
    device: str | torch.device = "cuda:0",
) -> ple.Caps:
    return ple.Caps(
        device=device,
        mode=mode,
        max_tokens=max_tokens,
        max_seqs=max_seqs,
        max_state_slots=max_state_slots,
        max_speculative_tokens=max_speculative_tokens,
        streams=streams,
        hidden_size=hidden_size,
        kernel_size=kernel_size,
        dilation=dilation,
    )


def _engram_geometry():
    return build_geometry(
        layer_ids=(1, 14), base_table_size=17, compressed_vocab_size=32
    )


def _engram_caps(
    *,
    max_tokens: int = 8,
    max_seqs: int = 2,
    max_requests: int = 4,
    vocab_size: int = 32,
    layer_id: int = 1,
    tp_size: int = 2,
    tp_rank: int = 0,
    device: str | torch.device = "cuda:0",
) -> engram.Caps:
    return engram.Caps(
        device=device,
        max_tokens=max_tokens,
        max_seqs=max_seqs,
        max_requests=max_requests,
        vocab_size=vocab_size,
        layer_id=layer_id,
        tp_size=tp_size,
        tp_rank=tp_rank,
    )


@pytest.mark.parametrize("mode", ("decode", "prefill", "mixed"))
def test_ple_compile_jobs_dedup_across_runtime_capacities(
    mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    dev = _sm121_device()
    cfg = PLE_TUNING.default_config(None, None)

    jobs = [
        ple.plan(
            _ple_caps(
                mode=mode,
                max_tokens=mt,
                max_seqs=ms,
                max_state_slots=slots,
            )
        )._compile_jobs(cfg, dev)
        for mt, ms, slots in (
            (1, 1, 1),
            (4, 2, 7),
            (16, 4, 64),
            (128, 32, 4096),
        )
    ]
    assert len(set(jobs)) == 1
    payload = jobs[0][0].args[0]
    assert payload["max_tokens"] == 1
    assert payload["max_seqs"] == 1
    assert payload["max_state_slots"] == 1
    PLE_TUNING.validate_query(PleQuery(**dict(payload)), None)

    # Distinct compile-specializing coordinates still yield distinct CompileJobs.
    base_job = jobs[0]
    for distinct in (
        _ple_caps(mode="prefill" if mode != "prefill" else "decode"),
        _ple_caps(mode=mode, max_speculative_tokens=5),
        _ple_caps(mode=mode, streams=2),
        _ple_caps(mode=mode, hidden_size=128),
        _ple_caps(mode=mode, kernel_size=3),
        _ple_caps(mode=mode, dilation=3),
    ):
        assert ple.plan(distinct)._compile_jobs(cfg, dev) != base_job

    # Materialize uses the canonical compile payload while preserving full query capacities.
    seen_payloads: list[dict[str, object]] = []
    monkeypatch.setattr(
        ple_prep,
        "compile_layer",
        lambda qp, cp, ordinal: seen_payloads.append(dict(qp))
        or ("p0", "p1", "p2", "p3", "p4"),
    )
    monkeypatch.setattr(ple_prep, "load_programs", lambda _p: None)
    p = ple.plan(_ple_caps(mode=mode, max_tokens=24, max_seqs=6, max_state_slots=128))
    selection = SimpleNamespace(config=cfg)
    state = p._materialize(selection, dev)
    assert len(seen_payloads) == 1
    assert seen_payloads[0]["max_tokens"] == 1
    assert seen_payloads[0]["max_seqs"] == 1
    assert seen_payloads[0]["max_state_slots"] == 1
    assert state.query.max_tokens == 24
    assert state.query.max_seqs == 6
    assert state.query.max_state_slots == 128


def test_engram_compile_jobs_dedup_per_operation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dev = _sm121_device()
    geometry = _engram_geometry()
    token_map = list(range(32))
    cfg = engram_prep.TUNING.default_config(None, None)

    # 1. Hash operation ignores max_tokens, max_seqs, max_requests, layer_id, tp_size, tp_rank.
    hash_jobs = [
        engram.plan(
            _engram_caps(
                max_tokens=mt,
                max_seqs=ms,
                max_requests=mr,
                layer_id=layer,
                tp_size=tp_size,
                tp_rank=tp_rank,
            ),
            token_map=token_map,
            geometry=geometry,
            invocation=FrozenMapping({"operation": "hash"}),
        )._compile_jobs(cfg, dev)
        for mt, ms, mr, layer, tp_size, tp_rank in (
            (1, 1, 1, 1, 1, 0),
            (5, 2, 4, 14, 2, 0),
            (16, 4, 8, 1, 4, 3),
            (256, 16, 32, 14, 8, 7),
        )
    ]
    assert len(set(hash_jobs)) == 1
    h_payload = hash_jobs[0][0].args[0]
    assert h_payload["max_tokens"] == 1
    assert h_payload["max_seqs"] == 1
    assert h_payload["max_requests"] == 1
    assert h_payload["layer_id"] == 0
    assert h_payload["tp_size"] == 1
    assert h_payload["tp_rank"] == 0
    assert h_payload["table_rows"] == 1
    engram_prep.TUNING.validate_query(engram_prep.EngramQuery(**dict(h_payload)), None)

    # Distinct pad_id / vocab_size still produce distinct hash CompileJobs.
    alt_map = [0, 1, 7, 3, 4, 5, 6, 2, *range(8, 32)]
    assert (
        engram.plan(
            _engram_caps(),
            token_map=alt_map,
            geometry=geometry,
            invocation=FrozenMapping({"operation": "hash"}),
        )._compile_jobs(cfg, dev)
        != hash_jobs[0]
    )

    # 2. Lookup operation ignores max_seqs, max_requests, layer_id (same table_rows), vocab_size, pad_id.
    lookup_jobs = [
        engram.plan(
            _engram_caps(
                max_tokens=16,
                max_seqs=ms,
                max_requests=mr,
                layer_id=1,
                tp_size=2,
                tp_rank=0,
            ),
            token_map=tmap,
            geometry=geometry,
            invocation=FrozenMapping({"operation": "lookup", "compact_rows": False}),
        )._compile_jobs(cfg, dev)
        for ms, mr, tmap in (
            (1, 1, token_map),
            (4, 8, alt_map),
            (16, 64, token_map),
        )
    ]
    assert len(set(lookup_jobs)) == 1
    l_payload = lookup_jobs[0][0].args[0]
    assert l_payload["max_tokens"] == 16
    assert l_payload["max_seqs"] == 1
    assert l_payload["max_requests"] == 1
    assert l_payload["layer_id"] == 0
    assert l_payload["vocab_size"] == 1
    assert l_payload["pad_id"] == 0
    engram_prep.TUNING.validate_query(engram_prep.EngramQuery(**dict(l_payload)), None)

    # Distinct lookup tl.constexpr fields stay distinct.
    for caps_kw, inv in (
        (dict(max_tokens=32), {"operation": "lookup", "compact_rows": False}),
        (
            dict(max_tokens=16, tp_rank=1),
            {"operation": "lookup", "compact_rows": False},
        ),
        (
            dict(max_tokens=16, layer_id=14),
            {"operation": "lookup", "compact_rows": False},
        ),
        (dict(max_tokens=16), {"operation": "lookup", "compact_rows": True}),
        (
            dict(max_tokens=16),
            {"operation": "lookup", "compact_rows": True, "resident_scales": True},
        ),
    ):
        assert (
            engram.plan(
                _engram_caps(**caps_kw),
                token_map=token_map,
                geometry=geometry,
                invocation=FrozenMapping(inv),
            )._compile_jobs(cfg, dev)
            != lookup_jobs[0]
        )

    # 3. Materialize forwards canonical payload while retaining full runtime caps/geometry.
    seen_payloads: list[dict[str, object]] = []
    monkeypatch.setattr(
        engram_prep,
        "copy_to_device_constant",
        lambda tensor, _device: tensor,
    )
    monkeypatch.setattr(
        engram_prep,
        "compile_engram",
        lambda qp, cp, ordinal: seen_payloads.append(dict(qp)) or ("c", "r", "h"),
    )
    monkeypatch.setattr(engram_prep, "load_programs", lambda progs: progs)
    p = engram.plan(
        _engram_caps(max_tokens=32, max_seqs=8, max_requests=16, layer_id=14),
        token_map=token_map,
        geometry=geometry,
        invocation=FrozenMapping({"operation": "hash"}),
    )
    from b12x.preparation.types import _CURRENT_PLAN

    token = _CURRENT_PLAN.set(p)
    try:
        state = p._materialize(SimpleNamespace(config=cfg), dev)
    finally:
        _CURRENT_PLAN.reset(token)
    assert len(seen_payloads) == 1
    assert seen_payloads[0]["max_tokens"] == 1
    assert seen_payloads[0]["layer_id"] == 0
    assert state.caps.max_tokens == 32
    assert state.caps.max_seqs == 8
    assert state.caps.max_requests == 16
    assert state.caps.layer_id == 14


def test_mla_reduce_norm_program_canonicalizes_inert_flags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rn._program.cache_clear()
    try:
        warmups: list[tuple[object, ...]] = []

        class _FakeCompiled:
            def _init_handles(self):
                pass

        def fake_warmup(*args, **kwargs):
            warmups.append((args, kwargs))
            return _FakeCompiled()

        monkeypatch.setattr(torch.cuda, "device", lambda _d: nullcontext())
        monkeypatch.setattr(rn.reduce_norm_mxfp8_kernel, "warmup", fake_warmup)

        # 1. split_angles is inert when fuse_kv_rope=False.
        p1 = rn._program(
            0,
            torch.bfloat16,
            torch.bfloat16,
            False,
            False,
            fuse_kv_rope=False,
            split_angles=False,
        )
        p2 = rn._program(
            0,
            torch.bfloat16,
            torch.bfloat16,
            False,
            False,
            fuse_kv_rope=False,
            split_angles=True,
        )
        assert p1 is p2
        assert len(warmups) == 1
        assert len(rn._program._values) == 1

        # 2. write_scale_rows is inert when skip_q8=True.
        p3 = rn._program(
            0,
            torch.bfloat16,
            torch.bfloat16,
            False,
            False,
            skip_q8=True,
            write_scale_rows=True,
        )
        p4 = rn._program(
            0,
            torch.bfloat16,
            torch.bfloat16,
            False,
            False,
            skip_q8=True,
            write_scale_rows=False,
        )
        assert p3 is p4
        assert len(warmups) == 2

        # 3. swa_page_size and swa_slot_dtype are inert when fuse_swa_write=False.
        p5 = rn._program(
            0,
            torch.bfloat16,
            torch.bfloat16,
            False,
            False,
            fuse_swa_write=False,
            swa_page_size=64,
            swa_slot_dtype=torch.int32,
        )
        assert p5 is p1
        assert len(warmups) == 2

        # 4. Active flags still produce distinct cache entries.
        p6 = rn._program(
            0,
            torch.bfloat16,
            torch.bfloat16,
            False,
            False,
            fuse_kv_rope=True,
            split_angles=False,
        )
        p7 = rn._program(
            0,
            torch.bfloat16,
            torch.bfloat16,
            False,
            False,
            fuse_kv_rope=True,
            split_angles=True,
        )
        p8 = rn._program(
            0,
            torch.bfloat16,
            torch.bfloat16,
            False,
            False,
            skip_q8=False,
            write_scale_rows=False,
        )
        assert p6 is not p7
        assert p8 is not p1
        assert len(warmups) == 5

        # 5. prepare_reduce_norm and _NormalizePartials agree on write_scale_rows=False when skip_q8=True.
        class _FakeLaunch:
            def __getitem__(self, _grid):
                return lambda *_args: None

        seen_calls: list[tuple[object, ...]] = []
        monkeypatch.setattr(
            rn,
            "_program",
            lambda *args: seen_calls.append(args) or _FakeLaunch(),
        )
        proj = SimpleNamespace(
            core=SimpleNamespace(
                device=torch.device("cuda", 0),
                lowering=SimpleNamespace(
                    policy=SimpleNamespace(split_k_slices=4),
                    kv_rope_dim=0,
                    quantize_swa_kv=False,
                    k_dtype="float8_e4m3fn",
                    has_reduce=True,
                ),
            )
        )
        norm = SimpleNamespace(
            query=mla_norm_mxfp8.Query(
                rows=16, query_weight_dtype="bfloat16", kv_weight_dtype="bfloat16"
            ),
            programmatic_serialization=False,
        )
        monkeypatch.setattr(rn, "supports_reduce_norm", lambda _p, _n: True)
        assert rn.prepare_reduce_norm(proj, norm, skip_q8=True, write_scale_rows=True)
        np_state = rn._NormalizePartials(
            16,
            (
                SimpleNamespace(dtype=torch.bfloat16),
                SimpleNamespace(dtype=torch.bfloat16),
                None,
                None,
                None,
                None,
                None,
                SimpleNamespace(dtype=torch.uint8),
            ),
            False,
            False,
            False,
            True,
            False,
            True,
            write_scale_rows=True,
            skip_q8=True,
        )
        partials = SimpleNamespace(
            shape=(4, 16, 1792),
            is_contiguous=lambda: True,
            device=torch.device("cuda", 0),
        )
        np_state.run(partials, None, 16 * 1792, 0, False)
        assert len(seen_calls) == 2
        assert seen_calls[0] == seen_calls[1]
        assert seen_calls[0][8] is False  # split_angles clamped when fuse_kv_rope=False
        assert seen_calls[0][9] is False  # write_scale_rows clamped when skip_q8=True
    finally:
        rn._program_compiled.cache_clear()


_DESCRIBE_CHILD = """
import json, multiprocessing
from types import SimpleNamespace
from b12x._lib import compile_pool
compile_pool._initialize_worker(
    0, (12, 1), "48d28d14-08f3-f3d1-cb99-20c3fa5eca41", "NVIDIA GB10",
    48, 232448, 232448, multiprocessing.get_context("spawn").Array("q", (0, 0)),
)
import torch
from b12x._lib.compile_pool import describe_compilation
from b12x.preparation import FrozenMapping
from b12x.sequence import engram, ple
from b12x.sequence.engram.geometry import build_geometry

device = torch.device("cuda", 0)
detected = SimpleNamespace(ordinal=0)

def describe(plan):
    cfg = plan.contract.default_config(plan.query, None)
    progs = set()
    for job in plan._compile_jobs(cfg, detected):
        for p in describe_compilation(job).programs:
            progs.add((p.dialect, p.key, p.name))
    return sorted(progs)

ple_a = describe(ple.plan(ple.Caps(
    device=device, mode="decode", max_tokens=1, max_seqs=1, max_state_slots=2,
    max_speculative_tokens=3, streams=4, hidden_size=64, kernel_size=4, dilation=2,
)))
ple_b = describe(ple.plan(ple.Caps(
    device=device, mode="decode", max_tokens=64, max_seqs=16, max_state_slots=1024,
    max_speculative_tokens=3, streams=4, hidden_size=64, kernel_size=4, dilation=2,
)))
geom = build_geometry(layer_ids=(1, 14), base_table_size=17, compressed_vocab_size=32)
tmap = list(range(32))
eng_a = describe(engram.plan(
    engram.Caps(device=device, max_tokens=1, max_seqs=1, max_requests=2, vocab_size=32, layer_id=1, tp_size=2, tp_rank=0),
    token_map=tmap, geometry=geom, invocation=FrozenMapping({"operation": "hash"}),
))
eng_b = describe(engram.plan(
    engram.Caps(device=device, max_tokens=130, max_seqs=8, max_requests=32, vocab_size=32, layer_id=14, tp_size=4, tp_rank=3),
    token_map=tmap, geometry=geom, invocation=FrozenMapping({"operation": "hash"}),
))
print(json.dumps({"ple_a": ple_a, "ple_b": ple_b, "eng_a": eng_a, "eng_b": eng_b}))
"""


def test_ple_and_engram_describe_compilation_dedup_subprocess() -> None:
    completed = subprocess.run(
        [sys.executable, "-c", _DESCRIBE_CHILD],
        capture_output=True,
        text=True,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    data = json.loads(completed.stdout)
    assert len(data["ple_a"]) == 5
    assert data["ple_a"] == data["ple_b"]
    assert len(data["eng_a"]) == 3
    assert data["eng_a"] == data["eng_b"]


@torch.inference_mode()
def test_ple_shared_programs_across_capacities_cuda_parity(tmp_path) -> None:
    from b12x._lib.compiler import clear_compile_cache
    from b12x.testing.reference.helpers import require_b12x

    device = require_b12x()
    torch.manual_seed(2201)

    clear_compile_cache()
    ple_prep.compile_layer.cache_clear()
    try:
        buckets = ((1, 1, 2), (5, 2, 4), (16, 4, 8))
        streams, hidden, ksize, dilation, max_spec = 4, 64, 4, 2, 2
        channels = streams * hidden
        state_length = dilation * (ksize - 1)
        state_cap = state_length + max_spec

        plans = [
            ple.plan(
                _ple_caps(
                    mode="prefill",
                    max_tokens=mt,
                    max_seqs=ms,
                    max_state_slots=slots,
                    max_speculative_tokens=max_spec,
                    streams=streams,
                    hidden_size=hidden,
                    kernel_size=ksize,
                    dilation=dilation,
                    device=device,
                )
            )
            for mt, ms, slots in buckets
        ]
        states: list[object] = []
        session = PreparationSession(
            autotune=False,
            prime=False,
            cache_dir=str(tmp_path),
            compile_workers=1,
        )
        result = session.prepare(
            tuple(
                p.request(
                    name=f"ple_dedup_{mt}_{ms}",
                    prepare_call=lambda st: (
                        states.append(st)
                        or PreparedCall(run=lambda: None, produce=lambda: None)
                    ),
                )
                for p, (mt, ms, _) in zip(plans, buckets)
            )
        )
        try:
            session.freeze()
            assert len({st.programs for st in states}) == 1

            for p, st, (mt, ms, slots) in zip(plans, states, buckets):
                residual = torch.randn(
                    (mt, streams, hidden), device=device, dtype=torch.bfloat16
                )
                key = torch.randn_like(residual)
                value = torch.randn((mt, hidden), device=device, dtype=torch.bfloat16)
                k_w = torch.randn(channels, device=device, dtype=torch.bfloat16) / 16
                q_w = torch.randn(channels, device=device, dtype=torch.bfloat16) / 16
                u_w = torch.randn(channels, device=device, dtype=torch.bfloat16) / 16
                conv_w = (
                    torch.randn((channels, ksize), device=device, dtype=torch.bfloat16)
                    / 16
                )
                # Partition mt tokens across ms sequences.
                starts = [0]
                for idx in range(ms):
                    remaining_seqs = ms - idx
                    remaining_toks = mt - starts[-1]
                    step = max(1, remaining_toks // remaining_seqs)
                    starts.append(starts[-1] + step)
                starts[-1] = mt
                q_starts = torch.tensor(starts, dtype=torch.int32, device=device)
                slot_ids = torch.arange(ms, dtype=torch.int64, device=device)
                fresh = torch.zeros(ms, dtype=torch.bool, device=device)
                accepted = torch.ones(ms, dtype=torch.int32, device=device)
                num_seqs = torch.tensor([ms], dtype=torch.int32, device=device)
                num_tokens = torch.tensor([mt], dtype=torch.int32, device=device)
                conv_state = torch.randn(
                    (slots, channels, state_cap), device=device, dtype=torch.bfloat16
                )
                conv_state_ref = conv_state.clone()
                out = torch.full(
                    (mt, streams, hidden),
                    float("nan"),
                    device=device,
                    dtype=torch.bfloat16,
                )
                (spec,) = st.layout.scratch_specs()
                scratch = torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
                binding = ple.bind(
                    p,
                    residual=residual,
                    key=key,
                    value=value,
                    k_norm_weight=k_w,
                    q_norm_weight=q_w,
                    u_norm_weight=u_w,
                    conv_weight=conv_w,
                    query_start_loc=q_starts,
                    state_slot_ids=slot_ids,
                    state_is_fresh=fresh,
                    num_accepted_tokens=accepted,
                    num_seqs=num_seqs,
                    num_tokens=num_tokens,
                    conv_state=conv_state,
                    out=out,
                    scratch=scratch,
                )
                ple.run_prefill(binding, eps=1e-6)
                torch.cuda.synchronize(device)
                ref_out, ref_state = ple_projected_packed_reference(
                    residual,
                    key,
                    value,
                    q_starts,
                    k_norm_weight=k_w,
                    q_norm_weight=q_w,
                    u_norm_weight=u_w,
                    conv_weight=conv_w,
                    eps=1e-6,
                    dilation=dilation,
                    prior_states=conv_state_ref[:ms, :, :state_length],
                )
                torch.testing.assert_close(out, ref_out, atol=2e-2, rtol=2e-2)
                torch.testing.assert_close(
                    conv_state[:ms, :, :state_length],
                    ref_state,
                    atol=2e-2,
                    rtol=2e-2,
                )
        finally:
            result.close()
            session.close()
    finally:
        ple_prep.compile_layer.cache_clear()
        clear_compile_cache()


@torch.inference_mode()
def test_engram_hash_shared_programs_across_capacities_and_layers_cuda_parity(
    tmp_path,
) -> None:
    from b12x._lib.compiler import clear_compile_cache
    from b12x.testing.reference.helpers import require_b12x

    device = require_b12x()
    torch.manual_seed(2202)

    clear_compile_cache()
    engram_prep.compile_engram.cache_clear()
    try:
        geometry = _engram_geometry()
        token_map = list(range(32))
        cases = (
            (1, 1, 2, 1),
            (5, 2, 4, 14),
            (130, 4, 8, 1),  # > _HASH_VEC_BLOCK_T (128) to exercise multi-CTA launch
        )
        plans = [
            engram.plan(
                _engram_caps(
                    max_tokens=mt,
                    max_seqs=ms,
                    max_requests=mr,
                    layer_id=layer,
                    device=device,
                ),
                token_map=token_map,
                geometry=geometry,
                invocation=FrozenMapping({"operation": "hash"}),
            )
            for mt, ms, mr, layer in cases
        ]
        states: list[object] = []
        session = PreparationSession(
            autotune=False,
            prime=False,
            cache_dir=str(tmp_path),
            compile_workers=1,
        )
        result = session.prepare(
            tuple(
                p.request(
                    name=f"engram_hash_dedup_{mt}_{layer}",
                    prepare_call=lambda st: (
                        states.append(st)
                        or PreparedCall(run=lambda: None, produce=lambda: None)
                    ),
                )
                for p, (mt, _ms, _mr, layer) in zip(plans, cases)
            )
        )
        try:
            session.freeze()
            assert len({st.programs for st in states}) == 1

            for p, st, (mt, ms, mr, layer) in zip(plans, states, cases):
                token_ids = torch.randint(
                    0, 32, (mt,), dtype=torch.int64, device=device
                )
                token_mask = torch.ones((mt,), dtype=torch.bool, device=device)
                starts = [0]
                for idx in range(ms):
                    rem_s = ms - idx
                    rem_t = mt - starts[-1]
                    starts.append(starts[-1] + max(1, rem_t // rem_s))
                starts[-1] = mt
                q_starts = torch.tensor(starts, dtype=torch.int32, device=device)
                req_slots = torch.arange(ms, dtype=torch.int32, device=device)
                history = torch.randint(
                    0, 32, (mr, 3), dtype=torch.int64, device=device
                )
                num_seqs = torch.tensor([ms], dtype=torch.int32, device=device)
                num_tokens = torch.tensor([mt], dtype=torch.int32, device=device)
                hash_ids = torch.full((mt, 24), -999, dtype=torch.int64, device=device)
                (spec,) = st.scratch_specs()
                scratch = torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
                binding = engram.bind(
                    p,
                    scratch=scratch,
                    token_ids=token_ids,
                    token_mask=token_mask,
                    query_start_loc=q_starts,
                    request_slots=req_slots,
                    committed_history=history,
                    num_seqs=num_seqs,
                    num_tokens=num_tokens,
                    hash_ids=hash_ids,
                )
                engram.run(binding)
                torch.cuda.synchronize(device)
                expected = hash_reference(
                    token_ids.cpu().tolist(),
                    token_mask.cpu().tolist(),
                    starts,
                    req_slots.cpu().tolist(),
                    history.cpu().tolist(),
                    token_map,
                    geometry,
                    layer,
                )
                assert torch.equal(hash_ids.cpu(), expected)
        finally:
            result.close()
            session.close()
    finally:
        engram_prep.compile_engram.cache_clear()
        clear_compile_cache()


@torch.inference_mode()
def test_mla_reduce_norm_inert_flags_share_program_cuda_parity() -> None:
    from b12x._lib.compiler import clear_compile_cache
    from b12x.testing.reference.helpers import require_b12x

    device = require_b12x()
    torch.manual_seed(2203)

    clear_compile_cache()
    rn._program.cache_clear()
    try:
        rows = 16
        partials = (
            torch.randn((4, rows, 1792), device=device, dtype=torch.float32) * 0.25
        )
        qw = torch.randn((1280,), device=device, dtype=torch.bfloat16) * 0.5 + 1.0
        kw = torch.randn((512,), device=device, dtype=torch.bfloat16) * 0.5 + 1.0
        projected = torch.empty((rows, 1792), device=device, dtype=torch.bfloat16)
        encoded = torch.empty((rows, 1280), device=device, dtype=torch.float8_e4m3fn)
        scale_rows = torch.empty((rows, 40), device=device, dtype=torch.uint8)
        scale_mma = torch.empty((128, 40), device=device, dtype=torch.uint8)

        q_a = torch.full(
            (rows, 1280), float("nan"), device=device, dtype=torch.bfloat16
        )
        kv_a = torch.full(
            (rows, 512), float("nan"), device=device, dtype=torch.bfloat16
        )
        rn.reduce_norm_partials(
            partials,
            qw,
            kw,
            projected,
            q_a,
            kv_a,
            encoded,
            scale_rows,
            scale_mma,
            write_scale_rows=True,
            skip_q8=True,
        )

        q_b = torch.full(
            (rows, 1280), float("nan"), device=device, dtype=torch.bfloat16
        )
        kv_b = torch.full(
            (rows, 512), float("nan"), device=device, dtype=torch.bfloat16
        )
        rn.reduce_norm_partials(
            partials,
            qw,
            kw,
            projected,
            q_b,
            kv_b,
            encoded,
            scale_rows,
            scale_mma,
            write_scale_rows=False,
            skip_q8=True,
        )
        torch.cuda.synchronize(device)

        assert len(rn._program._values) == 1
        assert torch.equal(q_a, q_b)
        assert torch.equal(kv_a, kv_b)

        summed = partials.sum(dim=0).to(torch.bfloat16).float()
        q_in, kv_in = summed[:, :1280], summed[:, 1280:]
        q_ref = (
            q_in
            * torch.rsqrt((q_in * q_in).mean(dim=-1, keepdim=True) + 1e-20)
            * qw.float()
        ).to(torch.bfloat16)
        kv_ref = (
            kv_in
            * torch.rsqrt((kv_in * kv_in).mean(dim=-1, keepdim=True) + 1e-20)
            * kw.float()
        ).to(torch.bfloat16)
        torch.testing.assert_close(q_a, q_ref, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(kv_a, kv_ref, atol=2e-2, rtol=2e-2)
    finally:
        rn._program.cache_clear()
        clear_compile_cache()
