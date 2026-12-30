"""Contract, cache-key, SASS, and GPU parity tests for short_conv evict_state tuning."""

from __future__ import annotations

import ast
from contextlib import nullcontext
from dataclasses import replace
import os
import pathlib
import re
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.preparation import (
    DetectedDevice,
    DeviceIdentity,
    FrozenMapping,
    ParameterBinding,
    PreparationSession,
    PreparedCall,
)
from b12x.preparation._efficiency import autotune_effort
from b12x.sequence import short_conv
from b12x.sequence.short_conv import _preparation as prep
from b12x.sequence.short_conv._tuning import (
    ShortConvConfig,
    ShortConvQuery,
    TUNING,
)

from ..conftest import require_b12x

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[4]
_B12X_ROOT = _REPO_ROOT / "flashinfer" / "experimental" / "b12x"
_CUTE_PATH = _B12X_ROOT / "sequence" / "short_conv" / "_cute_kernel.py"
_PREP_PATH = _B12X_ROOT / "sequence" / "short_conv" / "_preparation.py"

_SM121 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
_SM121_40 = DeviceIdentity("nvidia", (12, 1), 40, "NVIDIA GB10-40")
_SM120 = DeviceIdentity("nvidia", (12, 0), 170, "NVIDIA GeForce RTX 5090")
_SM103 = DeviceIdentity("nvidia", (10, 3), 148, "NVIDIA B300")
_UNBOUND = DetectedDevice(ordinal=None, identity=None)
_DEVICES: tuple[DeviceIdentity | DetectedDevice | None, ...] = (
    _SM121,
    _SM121_40,
    _SM120,
    _SM103,
    _UNBOUND,
    None,
)


def _query(**changes) -> ShortConvQuery:
    base = dict(
        mode="decode",
        channels=10240,
        kernel_size=4,
        dilation=1,
        max_tokens=4,
        max_seqs=1,
        max_state_slots=8,
        max_speculative_tokens=3,
        autotune_effort="default",
    )
    base.update(changes)
    return ShortConvQuery(**base)


def _choices(
    query: ShortConvQuery,
    device: DeviceIdentity | DetectedDevice | None,
    effort: str,
) -> set[ShortConvConfig]:
    active = replace(query, autotune_effort=effort)
    return {cfg for _, cfg in TUNING.choices(active, device)}


def test_evict_state_contract_metadata_and_source_invariants() -> None:
    """Verify TuningContract versions, knob metadata, and module-local PTX helpers."""
    assert TUNING.config_schema_version == 24
    assert TUNING.candidate_contract_version == 4
    assert TUNING.config_fields == frozenset(
        {"backend", "block_c", "token_block", "num_warps", "evict_state"}
    )
    knobs_by_name = {knob.name: knob for knob in TUNING.knobs}
    assert "evict_state" in knobs_by_name
    evict_knob = knobs_by_name["evict_state"]
    assert evict_knob.values == (False, True)
    assert evict_knob.binding is ParameterBinding.COMPILE
    assert evict_knob.when == FrozenMapping({"backend": "cute"})
    assert evict_knob.otherwise is False

    cute_src = _CUTE_PATH.read_text(encoding="utf-8")
    cute_tree = ast.parse(cute_src, filename=str(_CUTE_PATH))
    funcs = {
        node.name: ast.get_source_segment(cute_src, node) or ""
        for node in cute_tree.body
        if isinstance(node, ast.FunctionDef)
    }

    assert "_ld_global_cs_v2_u32" in funcs
    assert '"ld.global.cs.v2.u32 {$0, $1}, [$2];"' in funcs["_ld_global_cs_v2_u32"]
    assert '"=r,=r,l"' in funcs["_ld_global_cs_v2_u32"]
    assert "has_side_effects=True" in funcs["_ld_global_cs_v2_u32"]

    assert "_ld_global_cs_u16" in funcs
    assert '"ld.global.cs.u16 $0, [$1];"' in funcs["_ld_global_cs_u16"]
    assert '"=h,l"' in funcs["_ld_global_cs_u16"]
    assert "has_side_effects=True" in funcs["_ld_global_cs_u16"]

    assert "_st_global_cs_u16" in funcs
    assert "st.global.cs.u16 [$0], t;" in funcs["_st_global_cs_u16"]
    assert '"l,r"' in funcs["_st_global_cs_u16"]
    assert "has_side_effects=True" in funcs["_st_global_cs_u16"]

    for sym in (
        "_ld_global_cs_v2_u32",
        "_ld_global_cs_u16",
        "_st_global_cs_u16",
        "st_global_cs_v2_u32",
        "st_global_cs_v4_u32",
    ):
        assert sym in cute_src

    prep_src = _PREP_PATH.read_text(encoding="utf-8")
    assert re.search(r"_CUTE_SPEC_VERSION\s*=\s*6\b", prep_src)


def test_tuning_module_imports_without_cutlass() -> None:
    """_tuning.py stays pure-Python so TUNING.source_fingerprint avoids runtime deps."""
    code = (
        "import sys; sys.modules['cutlass'] = None; sys.modules['triton'] = None; "
        "from b12x.sequence.short_conv._tuning import TUNING; "
        "assert 'evict_state' in TUNING.config_fields"
    )
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = os.pathsep.join(
        [
            str(_REPO_ROOT / "flashinfer" / "experimental"),
            str(_REPO_ROOT),
            env.get("PYTHONPATH", ""),
        ]
    ).strip(os.pathsep)
    subprocess.run([sys.executable, "-c", code], check=True, env=env)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    ("changes", "expect_evict_tunable"),
    [
        (
            {
                "mode": "decode",
                "max_tokens": 4,
                "max_seqs": 1,
                "max_speculative_tokens": 3,
            },
            True,
        ),
        (
            {
                "mode": "decode",
                "max_tokens": 256,
                "max_seqs": 64,
                "max_speculative_tokens": 3,
            },
            True,
        ),
        (
            {
                "mode": "decode",
                "max_tokens": 128,
                "max_seqs": 64,
                "max_speculative_tokens": 1,
            },
            True,
        ),
        (
            {
                "mode": "decode",
                "max_tokens": 4,
                "max_seqs": 1,
                "max_speculative_tokens": 1000,
            },
            False,
        ),
        (
            {
                "mode": "decode",
                "max_tokens": 8,
                "max_seqs": 8,
                "max_speculative_tokens": 0,
            },
            False,
        ),
        (
            {
                "mode": "prefill",
                "max_tokens": 128,
                "max_seqs": 1,
                "max_speculative_tokens": 0,
            },
            False,
        ),
        (
            {
                "mode": "mixed",
                "max_tokens": 128,
                "max_seqs": 4,
                "max_speculative_tokens": 3,
            },
            False,
        ),
    ],
)
def test_evict_state_defaults_choices_and_validation(
    device: DeviceIdentity | DetectedDevice | None,
    changes: dict[str, object],
    expect_evict_tunable: bool,
) -> None:
    query = _query(**changes)
    default = TUNING.default_config(query, device)
    assert default.evict_state is False
    TUNING.validate_config(query, default, device)

    off_choices = _choices(query, device, "off")
    assert off_choices == {default}

    for effort in ("default", "audit"):
        choices = _choices(query, device, effort)
        assert default in choices
        cute_choices = [cfg for cfg in choices if cfg.backend == "cute"]
        triton_choices = [cfg for cfg in choices if cfg.backend == "triton"]
        assert all(cfg.evict_state is False for cfg in triton_choices)
        if expect_evict_tunable:
            assert {cfg.evict_state for cfg in cute_choices} == {False, True}
            if effort == "default":
                assert len(choices) == 2
                assert all(cfg.block_c == 32 for cfg in choices)
        else:
            assert cute_choices == []
            assert {cfg.evict_state for cfg in choices} == {False}
        for cfg in choices:
            TUNING.validate_config(query, cfg, device)
            encoded = FrozenMapping(TUNING.encode_config(cfg))
            assert TUNING.decode_config(encoded) == cfg

    # Triton configs must reject evict_state=True even under explicit override.
    with pytest.raises(ValueError, match="evict_state=False"):
        TUNING.validate_config(
            query,
            ShortConvConfig(
                backend="triton",
                block_c=128,
                token_block=1,
                num_warps=4,
                evict_state=True,
            ),
            device,
        )


def test_short_conv_config_from_config_and_validate_reject_invalid_evict_state() -> (
    None
):
    with pytest.raises(ValueError, match="evict_state"):
        ShortConvConfig.from_config(
            FrozenMapping(
                {"backend": "cute", "block_c": 32, "token_block": 1, "num_warps": 0}
            )
        )
    with pytest.raises(ValueError, match="evict_state"):
        ShortConvConfig.from_config(
            FrozenMapping(
                {
                    "backend": "cute",
                    "block_c": 32,
                    "token_block": 1,
                    "num_warps": 0,
                    "evict_state": False,
                    "extra": 1,
                }
            )
        )
    query = _query()
    for bad in (0, 1, None, "true"):
        with pytest.raises(TypeError, match="evict_state"):
            ShortConvConfig.from_config(
                FrozenMapping(
                    {
                        "backend": "cute",
                        "block_c": 32,
                        "token_block": 1,
                        "num_warps": 0,
                        "evict_state": bad,
                    }
                )
            )
        with pytest.raises(TypeError, match="evict_state"):
            TUNING.validate_config(
                query,
                ShortConvConfig(
                    backend="cute",
                    block_c=32,
                    token_block=1,
                    num_warps=0,
                    evict_state=bad,  # type: ignore[arg-type]
                ),
                _SM121,
            )


def test_compile_jobs_and_cute_spec_keys_differentiate_evict_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """evict_state=False/True emit distinct CompileJobs and cubin specs while keeping dedup."""
    detected = DetectedDevice(0, _SM121)
    cfg_false = ShortConvConfig(
        backend="cute", block_c=32, token_block=1, num_warps=0, evict_state=False
    )
    cfg_true = ShortConvConfig(
        backend="cute", block_c=32, token_block=1, num_warps=0, evict_state=True
    )

    jobs_false = {
        short_conv.plan(
            short_conv.Caps(
                device="cuda:0",
                mode="decode",
                channels=10240,
                kernel_size=4,
                dilation=1,
                max_tokens=b * 4,
                max_seqs=b,
                max_state_slots=slots,
                max_speculative_tokens=3,
            )
        )._compile_jobs(cfg_false, detected)
        for b, slots in ((2, 16), (16, 128), (64, 512))
    }
    jobs_true = {
        short_conv.plan(
            short_conv.Caps(
                device="cuda:0",
                mode="decode",
                channels=10240,
                kernel_size=4,
                dilation=1,
                max_tokens=b * 4,
                max_seqs=b,
                max_state_slots=slots,
                max_speculative_tokens=3,
            )
        )._compile_jobs(cfg_true, detected)
        for b, slots in ((2, 16), (16, 128), (64, 512))
    }
    assert len(jobs_false) == 1
    assert len(jobs_true) == 1
    assert jobs_false != jobs_true
    assert next(iter(jobs_false))[0].args[1]["evict_state"] is False
    assert next(iter(jobs_true))[0].args[1]["evict_state"] is True

    captured: list[tuple[bool, object]] = []
    monkeypatch.setattr(torch.cuda, "device", lambda _ord: nullcontext())
    monkeypatch.setattr(prep, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(
        prep,
        "make_ptr",
        lambda dt, addr, space, assumed_align=1: (dt, addr, assumed_align),
    )

    def _fake_compile(kernel, *args, compile_spec):
        del args
        captured.append((kernel.evict_state, compile_spec))
        return compile_spec

    monkeypatch.setattr(prep, "b12x_compile", _fake_compile)
    q = _query(max_seqs=8, max_tokens=32, max_speculative_tokens=3)
    compile_fn = prep.compile_pipeline.__wrapped__
    compile_fn(prep._compile_query_payload(q, cfg_false), cfg_false.to_dict(), 0)
    compile_fn(prep._compile_query_payload(q, cfg_true), cfg_true.to_dict(), 0)

    assert len(captured) == 2
    assert captured[0][0] is False
    assert captured[1][0] is True
    assert captured[0][1].version == 6
    assert captured[1][1].version == 6
    assert captured[0][1].hash_key != captured[1][1].hash_key
    assert captured[0][1].json_key != captured[1][1].json_key


def _make_gpu_case(
    device: torch.device,
    *,
    channels: int,
    kernel_size: int,
    dilation: int,
    max_spec: int,
    max_seqs: int,
    seed: int,
):
    torch.manual_seed(seed)
    q_len = max_spec + 1
    max_tokens = max_seqs * q_len
    state_length = dilation * (kernel_size - 1)
    state_capacity = state_length + max_spec
    slots = max(max_seqs + 4, 8)

    if max_seqs == 1:
        live_seqs = 1
        lengths = [q_len]
        slot_ids = [1]
        fresh = [False]
        accepted = [max_spec + 1]
    else:
        # Exercise partial batch (padded trailing rows), fresh state, rollback > 1,
        # and negative (inactive) slot in one batch.
        live_seqs = max_seqs - 1
        lengths = [q_len if i % 2 == 0 else max(1, q_len - 1) for i in range(live_seqs)]
        slot_ids = [i + 1 for i in range(max_seqs)]
        slot_ids[live_seqs - 1] = -1
        fresh = [i == 1 for i in range(max_seqs)]
        accepted = [min(max_spec + 1, 2) if i == 0 else 1 for i in range(max_seqs)]

    qsl = [0]
    for length in lengths:
        qsl.append(qsl[-1] + length)
    live_tokens = qsl[-1]
    while len(qsl) < max_seqs + 1:
        qsl.append(live_tokens)

    args = dict(
        x=torch.randn((max_tokens, channels), dtype=torch.bfloat16, device=device)
        * 0.5,
        conv_weight=torch.randn(
            (channels, kernel_size), dtype=torch.bfloat16, device=device
        )
        * 0.25,
        conv_state=torch.randn(
            (slots, channels, state_capacity), dtype=torch.bfloat16, device=device
        )
        * 0.5,
        out=torch.full(
            (max_tokens, channels), float("nan"), dtype=torch.bfloat16, device=device
        ),
        query_start_loc=torch.tensor(qsl, dtype=torch.int32, device=device),
        state_slot_ids=torch.tensor(slot_ids, dtype=torch.int64, device=device),
        state_is_fresh=torch.tensor(fresh, dtype=torch.bool, device=device),
        num_accepted_tokens=torch.tensor(accepted, dtype=torch.int32, device=device),
        num_seqs=torch.tensor([live_seqs], dtype=torch.int32, device=device),
        num_tokens=torch.tensor([live_tokens], dtype=torch.int32, device=device),
    )
    caps = short_conv.Caps(
        device=device,
        mode="decode",
        channels=channels,
        kernel_size=kernel_size,
        dilation=dilation,
        max_tokens=max_tokens,
        max_seqs=max_seqs,
        max_state_slots=slots,
        max_speculative_tokens=max_spec,
        round_before_silu=True,
    )
    return caps, args, live_seqs, live_tokens


@torch.inference_mode()
@pytest.mark.parametrize(
    ("label", "channels", "kernel_size", "dilation", "max_spec", "max_seqs"),
    [
        ("direct_cap4", 256, 4, 1, 1, 4),
        ("vec16_cap6", 256, 4, 1, 3, 4),
        ("scalar_tail_cap6", 250, 4, 1, 3, 4),
        ("single_seq_d3_cap12", 256, 4, 3, 3, 1),
    ],
)
def test_short_conv_evict_state_bit_exact_sass_and_cudagraph(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    label: str,
    channels: int,
    kernel_size: int,
    dilation: int,
    max_spec: int,
    max_seqs: int,
) -> None:
    """Verify bit-exact parity, STACK:0, <=REG, LDG/STG.EF SASS, and CUDAGraph replay."""
    device = require_b12x()
    pytest.importorskip("cutlass")
    pytest.importorskip("cuda.bindings.driver")
    from b12x._lib.compiler import clear_compile_cache
    from tests.experimental.b12x.sequence.test_short_conv_tuning_gpu import (
        _fp32_reference,
    )
    from tests.experimental.b12x.test_sm120_decode_pdl import (
        _extract_em_cuda_cubins,
        _find_cuobjdump,
    )

    cuobjdump = _find_cuobjdump()
    if cuobjdump is None:
        pytest.skip("cuobjdump not found")

    caps, base_args, live_seqs, live_tokens = _make_gpu_case(
        device,
        channels=channels,
        kernel_size=kernel_size,
        dilation=dilation,
        max_spec=max_spec,
        max_seqs=max_seqs,
        seed=500 + channels + max_spec + dilation + max_seqs,
    )
    prior_state = base_args["conv_state"].clone()
    expected_out, expected_state = _fp32_reference(
        base_args["x"],
        base_args["conv_weight"],
        prior_state,
        base_args["query_start_loc"],
        base_args["state_slot_ids"],
        base_args["state_is_fresh"],
        base_args["num_accepted_tokens"],
        None,
        live_seqs,
        mode="decode",
        dilation=dilation,
        max_speculative_tokens=max_spec,
        round_before_silu=True,
    )

    results: dict[bool, tuple[torch.Tensor, torch.Tensor, int, int, int, int]] = {}
    try:
        for evict in (False, True):
            sub_cache = tmp_path / f"{label}_evict_{int(evict)}"
            sub_cache.mkdir(parents=True, exist_ok=True)
            monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(sub_cache))
            clear_compile_cache()
            prep.compile_pipeline.cache_clear()

            args = {k: v.clone() for k, v in base_args.items()}
            cfg = ShortConvConfig(
                backend="cute",
                block_c=32,
                token_block=1,
                num_warps=0,
                evict_state=evict,
            )
            decl = short_conv.plan(
                caps,
                invocation=short_conv.invocation_from_tensors(**args),
                override=cfg,
            )
            scratch = {
                sp.name: torch.empty(sp.shape, dtype=sp.dtype, device=sp.device)
                for sp in decl.scratch_specs()
            }
            bound: list[short_conv.Binding] = []

            def _make_pc(t=args, sc=scratch, b_out=bound, d=decl):
                def _pc(state):
                    b = state.bind(plan=d, scratch=sc, **t)
                    b_out.clear()
                    b_out.append(b)
                    return PreparedCall(
                        run=lambda: state.run(b),
                        output=b.out,
                        restore=lambda: t["conv_state"].copy_(prior_state),
                    )

                return _pc

            graph = torch.cuda.CUDAGraph()
            with PreparationSession(
                device=device,
                autotune=False,
                cache_dir=sub_cache / "sel",
                compile_workers=0,
            ) as session:
                session.prepare((decl.request(name="sc", prepare_call=_make_pc()),))
                assert decl.selection.config == cfg
                args["conv_state"].copy_(prior_state)
                args["out"].fill_(float("nan"))
                short_conv.run(bound[0])
                torch.cuda.synchronize(device)
                eager_out = args["out"].clone()
                eager_state = args["conv_state"].clone()

                args["conv_state"].copy_(prior_state)
                with session.capture(), torch.cuda.graph(graph):
                    short_conv.run(bound[0])
                session.freeze()
                args["conv_state"].copy_(prior_state)
                args["out"].fill_(float("nan"))
                with kernel_resolution_guard(
                    f"frozen short_conv {label} evict={evict}"
                ):
                    graph.replay()
                    torch.cuda.synchronize(device)
                assert torch.equal(args["out"], eager_out)
                assert torch.equal(args["conv_state"], eager_state)
                graph.reset()

            objs = sorted(sub_cache.rglob("*.o"))
            assert len(objs) == 1
            regs: list[int] = []
            ldg_ef = 0
            stg_ef = 0
            stg_out_non_ef = 0
            for idx, cubin in enumerate(_extract_em_cuda_cubins(objs[0])):
                cubin_path = sub_cache / f"{objs[0].stem}_{idx}.cubin"
                cubin_path.write_bytes(cubin)
                res = subprocess.check_output(
                    [cuobjdump, "--dump-resource-usage", str(cubin_path)],
                    text=True,
                )
                assert "STACK:0" in res, f"Stack spill in {label} evict={evict}:\n{res}"
                m = re.search(r"REG:(\d+)", res)
                assert m is not None
                regs.append(int(m.group(1)))
                sass = subprocess.check_output(
                    [cuobjdump, "--dump-sass", str(cubin_path)], text=True
                )
                ldg_ef += len(re.findall(r"\bLDG\.E(?:\.[A-Z0-9]+)*\.EF\b", sass))
                stg_ef += len(re.findall(r"\bSTG\.E(?:\.[A-Z0-9]+)*\.EF\b", sass))
                # out_ptr stores remain unhinted (non-.EF) STG.E.U16.
                stg_out_non_ef += len(re.findall(r"\bSTG\.E\.U16\b(?!\.EF\b)", sass))
            assert len(regs) == 1
            results[evict] = (
                eager_out,
                eager_state,
                regs[0],
                ldg_ef,
                stg_ef,
                stg_out_non_ef,
            )

        out_f, state_f, reg_f, ldg_f, stg_f, stg_out_f = results[False]
        out_t, state_t, reg_t, ldg_t, stg_t, stg_out_t = results[True]

        assert ldg_f == 0 and stg_f == 0
        assert ldg_t > 0 and stg_t > 0
        assert stg_out_f > 0 and stg_out_t > 0
        assert reg_t <= reg_f, (
            f"{label}: unexpected register growth evict=True {reg_t} > evict=False {reg_f}"
        )
        assert torch.equal(out_t, out_f)
        assert torch.equal(state_t, state_f)
        assert bool(torch.isfinite(out_t).all())
        if live_tokens < caps.max_tokens:
            assert bool((out_t[live_tokens:] == 0).all())
        torch.testing.assert_close(out_t, expected_out, rtol=0.01, atol=0.02)
        torch.testing.assert_close(state_t, expected_state, rtol=0.0, atol=0.0)
    finally:
        clear_compile_cache()
        prep.compile_pipeline.cache_clear()


@torch.inference_mode()
def test_preparation_session_autotunes_evict_state_end_to_end(
    tmp_path: pathlib.Path,
) -> None:
    """PreparationSession(autotune=True) races evict_state and captures cleanly."""
    device = require_b12x()
    from tests.experimental.b12x.sequence.test_short_conv_tuning_gpu import (
        _fp32_reference,
    )

    caps, args, live_seqs, _ = _make_gpu_case(
        device,
        channels=1024,
        kernel_size=4,
        dilation=1,
        max_spec=3,
        max_seqs=4,
        seed=888,
    )
    prior_state = args["conv_state"].clone()
    expected_out, expected_state = _fp32_reference(
        args["x"],
        args["conv_weight"],
        prior_state,
        args["query_start_loc"],
        args["state_slot_ids"],
        args["state_is_fresh"],
        args["num_accepted_tokens"],
        None,
        live_seqs,
        mode="decode",
        dilation=caps.dilation,
        max_speculative_tokens=caps.max_speculative_tokens,
        round_before_silu=caps.round_before_silu,
    )

    with autotune_effort("default"):
        decl = short_conv.plan(
            caps, invocation=short_conv.invocation_from_tensors(**args)
        )
    scratch = {
        sp.name: torch.empty(sp.shape, dtype=sp.dtype, device=sp.device)
        for sp in decl.scratch_specs()
    }
    bound: list[short_conv.Binding] = []

    def _make_call(state):
        b = state.bind(plan=decl, scratch=scratch, **args)
        bound.clear()
        bound.append(b)
        return PreparedCall(
            run=lambda: state.run(b),
            produce=lambda: args["conv_state"].copy_(prior_state),
            restore=lambda: args["conv_state"].copy_(prior_state),
            output=b.out,
        )

    graph = torch.cuda.CUDAGraph()
    with PreparationSession(
        device=device,
        autotune=True,
        compile_workers=0,
        cache_dir=tmp_path / "sel",
    ) as session:
        session.prepare(
            (
                decl.request(
                    name="short_conv_evict",
                    prepare_call=_make_call,
                    benchmark_call=_make_call,
                ),
            )
        )
        assert decl.selection.source == "tuned"
        assert isinstance(decl.selection.config, ShortConvConfig)
        assert decl.selection.config.backend == "cute"
        assert decl.selection.config.block_c == 32
        assert isinstance(decl.selection.config.evict_state, bool)
        assert decl._prepared.owners == ()

        args["conv_state"].copy_(prior_state)
        with session.capture(), torch.cuda.graph(graph):
            short_conv.run(bound[0])
        session.freeze()

        args["conv_state"].copy_(prior_state)
        args["out"].fill_(float("nan"))
        with kernel_resolution_guard("frozen short_conv autotuned replay"):
            graph.replay()
            torch.cuda.synchronize(device)
        torch.testing.assert_close(args["out"], expected_out, rtol=0.01, atol=0.02)
        torch.testing.assert_close(
            args["conv_state"], expected_state, rtol=0.0, atol=0.0
        )
        graph.reset()
