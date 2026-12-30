"""Contract, cache-key, SASS, and GPU parity tests for GDN decode evict_state tuning."""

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

from b12x.preparation import (
    AutotuneEffort,
    DetectedDevice,
    DeviceIdentity,
    FrozenMapping,
    ParameterBinding,
    PreparationSession,
    PreparedCall,
)
from b12x.preparation.tuning import CandidateIterator
from b12x.sequence import gdn_decode as gdn
from b12x.sequence.gdn_decode import _preparation
from b12x.sequence.gdn_decode._tuning import GdnConfig, GdnQuery, TUNING
from b12x.testing.reference.helpers import require_b12x

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[4]
_B12X_ROOT = _REPO_ROOT / "flashinfer" / "experimental" / "b12x"
_CUTE_PATH = _B12X_ROOT / "sequence" / "gdn_decode" / "_cute_kernels.py"
_KERNELS_PATH = _B12X_ROOT / "sequence" / "gdn_decode" / "_kernels.py"

_SM121 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
_SM120 = DeviceIdentity("nvidia", (12, 0), 170, "NVIDIA GeForce RTX 5090")
_SM103 = DeviceIdentity("nvidia", (10, 3), 148, "NVIDIA B300")
_DEVICES: tuple[DeviceIdentity | None, ...] = (_SM121, _SM120, _SM103, None)


def _choices_for_effort(
    query: GdnQuery, device: DeviceIdentity | None, effort: str
) -> set[GdnConfig]:
    cfg = TUNING.configure(query, device=device)
    space = replace(cfg.space, autotune_effort=AutotuneEffort(effort))
    return {choice for _, choice in CandidateIterator(replace(cfg, space=space))}


def _scalar_query(
    *,
    key_heads: int = 16,
    value_heads: int = 32,
    state_dtype: str = "bfloat16",
    max_seqs: int = 8,
    columns: int = 1,
) -> GdnQuery:
    return GdnQuery(
        gate_activation="silu",
        qk_l2norm=True,
        state_dtype=state_dtype,
        key_heads=key_heads,
        value_heads=value_heads,
        max_seqs=max_seqs,
        max_tokens=max_seqs * columns,
        state_index_columns=columns,
        max_state_slots=max_seqs * columns + 2,
        null_state_index=0,
        decay_mode="scalar_gdn",
    )


def _kda_query(
    *,
    heads: int = 16,
    state_dtype: str = "float32",
    max_seqs: int = 8,
    columns: int = 1,
    recover_speculative_state: bool = False,
) -> GdnQuery:
    return GdnQuery(
        gate_activation="sigmoid",
        qk_l2norm=True,
        state_dtype=state_dtype,
        key_heads=heads,
        value_heads=heads,
        max_seqs=max_seqs,
        max_tokens=max_seqs * columns,
        state_index_columns=columns,
        max_state_slots=max_seqs * columns + 2,
        null_state_index=0,
        decay_mode="kda",
        recover_speculative_state=recover_speculative_state,
    )


def test_evict_state_contract_metadata_and_source_invariants() -> None:
    """Verify TuningContract versions, knob metadata, and PTX/Triton source contracts."""
    assert TUNING.config_schema_version == 23
    assert TUNING.candidate_contract_version == 5
    assert TUNING.config_fields == frozenset(
        {"backend", "recurrent_block_v", "evict_state"}
    )
    knobs_by_name = {knob.name: knob for knob in TUNING.knobs}
    assert "evict_state" in knobs_by_name
    evict_knob = knobs_by_name["evict_state"]
    assert evict_knob.values == (False, True)
    assert evict_knob.binding is ParameterBinding.COMPILE

    cute_src = _CUTE_PATH.read_text(encoding="utf-8")
    cute_tree = ast.parse(cute_src, filename=str(_CUTE_PATH))
    ld_cs_fn = next(
        node
        for node in cute_tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_ld_global_cs_v4_f32"
    )
    ld_cs_seg = ast.get_source_segment(cute_src, ld_cs_fn) or ""
    assert '"ld.global.cs.v4.f32 {$0, $1, $2, $3}, [$4];"' in ld_cs_seg
    assert '"=f,=f,=f,=f,l"' in ld_cs_seg
    assert "has_side_effects=True" in ld_cs_seg

    for sym in (
        "ld_global_cs_v4_u32",
        "_ld_global_cs_v4_f32",
        "st_global_cs_v4_u32",
        "st_global_cs_v4_f32",
    ):
        assert sym in cute_src
    assert re.search(r'"sequence\.gdn_decode\.packed_recurrent_qwen",\s*6,', cute_src)

    kernels_src = _KERNELS_PATH.read_text(encoding="utf-8")
    assert "EVICT_STATE: tl.constexpr = False" in kernels_src
    assert 'eviction_policy="evict_first"' in kernels_src


def test_tuning_module_imports_without_cutlass() -> None:
    """_tuning.py stays pure-Python so TUNING.source_fingerprint avoids runtime deps."""
    code = (
        "import sys; sys.modules['cutlass'] = None; "
        "from b12x.sequence.gdn_decode._tuning import TUNING; "
        "assert 'evict_state' in TUNING.config_fields"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(_REPO_ROOT), str(_B12X_ROOT / "_compat"), env.get("PYTHONPATH", "")]
    ).strip(os.pathsep)
    subprocess.run([sys.executable, "-c", code], check=True, env=env)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    ("query", "expect_evict_tunable"),
    [
        (_scalar_query(key_heads=16, value_heads=16, state_dtype="bfloat16"), True),
        (_scalar_query(key_heads=16, value_heads=32, state_dtype="bfloat16"), True),
        (_scalar_query(key_heads=8, value_heads=24, state_dtype="float32"), True),
        (
            _kda_query(
                heads=16, state_dtype="float32", recover_speculative_state=False
            ),
            True,
        ),
        (
            _kda_query(
                heads=16, state_dtype="bfloat16", recover_speculative_state=False
            ),
            True,
        ),
        (
            _kda_query(heads=16, state_dtype="float32", recover_speculative_state=True),
            False,
        ),
    ],
)
def test_evict_state_defaults_choices_and_validation(
    device: DeviceIdentity | None,
    query: GdnQuery,
    expect_evict_tunable: bool,
) -> None:
    default = TUNING.default_config(query, device)
    assert default.evict_state is False
    TUNING.validate_config(query, default, device)

    off_choices = _choices_for_effort(query, device, "off")
    assert off_choices == {default}

    for effort in ("default", "audit"):
        choices = _choices_for_effort(query, device, effort)
        assert default in choices
        evict_values = {cfg.evict_state for cfg in choices}
        assert evict_values == ({False, True} if expect_evict_tunable else {False})
        for cfg in choices:
            TUNING.validate_config(query, cfg, device)
            encoded = FrozenMapping(TUNING.encode_config(cfg))
            assert TUNING.decode_config(encoded) == cfg

    if not expect_evict_tunable:
        with pytest.raises(ValueError, match="evict_state=False"):
            TUNING.validate_config(
                query,
                GdnConfig(
                    backend=default.backend,
                    recurrent_block_v=default.recurrent_block_v,
                    evict_state=True,
                ),
                device,
            )


def test_gdn_config_from_config_and_validate_reject_invalid_evict_state() -> None:
    with pytest.raises(ValueError, match="evict_state"):
        GdnConfig.from_config(
            FrozenMapping({"backend": "cutedsl", "recurrent_block_v": 32})
        )
    with pytest.raises(ValueError, match="evict_state"):
        GdnConfig.from_config(
            FrozenMapping(
                {
                    "backend": "cutedsl",
                    "recurrent_block_v": 32,
                    "evict_state": False,
                    "extra": 1,
                }
            )
        )
    query = _scalar_query()
    for bad in (0, 1, None, "true"):
        with pytest.raises(TypeError, match="evict_state"):
            GdnConfig.from_config(
                FrozenMapping(
                    {
                        "backend": "cutedsl",
                        "recurrent_block_v": 32,
                        "evict_state": bad,
                    }
                )
            )
        with pytest.raises(TypeError, match="evict_state"):
            TUNING.validate_config(
                query,
                GdnConfig(
                    backend="cutedsl",
                    recurrent_block_v=32,
                    evict_state=bad,  # type: ignore[arg-type]
                ),
                _SM121,
            )


@pytest.mark.parametrize(
    ("decay_mode", "key_heads", "value_heads", "gate_activation", "backend"),
    [
        ("scalar_gdn", 16, 32, "silu", "cutedsl"),
        ("kda", 16, 16, "sigmoid", "triton"),
    ],
)
def test_compile_jobs_differentiate_evict_state(
    decay_mode: str,
    key_heads: int,
    value_heads: int,
    gate_activation: str,
    backend: str,
) -> None:
    caps = gdn.Caps(
        device=torch.device("cuda", 0),
        max_tokens=16,
        max_seqs=16,
        max_state_slots=32,
        key_heads=key_heads,
        value_heads=value_heads,
        state_index_columns=1,
        state_dtype=torch.float32,
        gate_activation=gate_activation,
        decay_mode=decay_mode,
        null_state_index=0,
    )
    decl = gdn.plan(caps)
    detected = DetectedDevice(0, _SM121)
    jobs_false = decl._compile_jobs(
        GdnConfig(backend=backend, recurrent_block_v=32, evict_state=False), detected
    )
    jobs_true = decl._compile_jobs(
        GdnConfig(backend=backend, recurrent_block_v=32, evict_state=True), detected
    )
    assert jobs_false != jobs_true
    assert jobs_false[0].args[1]["evict_state"] is False
    assert jobs_true[0].args[1]["evict_state"] is True


def test_cute_compile_cache_and_spec_keys_distinct_for_evict_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """evict_state=False and evict_state=True never alias one cubin or cache entry."""
    pytest.importorskip("cutlass")
    pytest.importorskip("cuda.bindings.driver")
    from b12x._lib.compile_plan import ProgramKey
    from b12x.sequence.gdn_decode import _cute_kernels

    captured_specs: list[tuple[bool, object]] = []

    def _fake_compile(kernel, *args, compile_spec=None, **kwargs):
        del args, kwargs
        captured_specs.append((kernel.evict_state, compile_spec))

        def _raw(*_call_args):
            return None

        _raw.__b12x_programs__ = (ProgramKey("cute", compile_spec.hash_key),)
        return _raw

    monkeypatch.setattr(_cute_kernels, "b12x_compile", _fake_compile)
    monkeypatch.setattr(_cute_kernels, "_fake_pointer", lambda *_a, **_kw: 0)
    monkeypatch.setattr(_cute_kernels, "current_cuda_stream", lambda: "stream")
    monkeypatch.setattr(
        _cute_kernels, "raise_if_kernel_resolution_frozen", lambda *a, **kw: None
    )
    monkeypatch.setattr(_cute_kernels, "Binding", SimpleNamespace)
    monkeypatch.setattr(torch.cuda, "device", lambda *_a, **_kw: nullcontext())

    caps = SimpleNamespace(
        max_seqs=4,
        max_tokens=4,
        state_index_columns=1,
        key_heads=16,
        value_heads=32,
        key_head_dim=128,
        value_head_dim=128,
        qk_l2norm=True,
        null_state_index=0,
        gate_activation="silu",
    )
    state = SimpleNamespace(
        dtype=torch.bfloat16,
        stride=lambda: (32 * 128 * 128, 128 * 128, 128, 1),
    )

    def _fake_binding(evict_state: bool):
        return SimpleNamespace(
            _state=SimpleNamespace(
                caps=caps,
                config=GdnConfig(
                    backend="cutedsl",
                    recurrent_block_v=32,
                    evict_state=evict_state,
                ),
            ),
            output=SimpleNamespace(device=torch.device("cuda", 0)),
            recurrent_state=state,
            state_indices=SimpleNamespace(dtype=torch.int32),
            A_log=SimpleNamespace(dtype=torch.float32),
            dt_bias=SimpleNamespace(dtype=torch.bfloat16),
        )

    _cute_kernels.clear_packed_recurrent_qwen_cache()
    try:
        k_false, fn_false = _cute_kernels._compile(_fake_binding(False), use_pdl=True)
        k_true, fn_true = _cute_kernels._compile(_fake_binding(True), use_pdl=True)
        assert k_false != k_true
        assert k_false[-1] is False and k_true[-1] is True
        assert fn_false is not fn_true
        assert len(captured_specs) == 2
        assert captured_specs[0][0] is False
        assert captured_specs[1][0] is True
        assert captured_specs[0][1].hash_key != captured_specs[1][1].hash_key
        assert captured_specs[0][1].json_key != captured_specs[1][1].json_key
    finally:
        _cute_kernels.clear_packed_recurrent_qwen_cache()


def _make_gpu_tensors(
    device: torch.device,
    caps: gdn.Caps,
    lengths: tuple[int, ...],
    seed: int,
    *,
    include_null_seq: bool = True,
) -> dict[str, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    m, n, slots = caps.max_tokens, caps.max_seqs, caps.max_state_slots
    h, cols = caps.value_heads, caps.state_index_columns
    starts = [0]
    for length in lengths:
        starts.append(starts[-1] + length)
    live_tokens = starts[-1]
    starts_padded = starts + [live_tokens] * (n + 1 - len(starts))
    state_indices = torch.zeros((n, cols), dtype=torch.int32)
    next_slot = 1
    for i in range(n):
        if include_null_seq and i == len(lengths) - 1 and caps.null_state_index == 0:
            state_indices[i, :] = 0
            continue
        for c in range(cols):
            state_indices[i, c] = next_slot % slots
            if state_indices[i, c] == 0:
                state_indices[i, c] = 1
            next_slot += 1

    common = dict(
        mixed_qkv=(torch.randn((m, caps.packed_qkv_width), generator=gen) * 0.25)
        .to(torch.bfloat16)
        .to(device),
        z=(torch.randn((m, h, 128), generator=gen) * 0.5).to(torch.bfloat16).to(device),
        A_log=(-torch.rand((h,), generator=gen) * 2.0).to(torch.float32).to(device),
        norm_weight=(torch.randn((128,), generator=gen) * 0.25 + 1.0)
        .to(torch.bfloat16)
        .to(device),
        recurrent_state=(torch.randn((slots, h, 128, 128), generator=gen) * 0.1)
        .to(caps.state_dtype)
        .to(device),
        query_start_loc=torch.tensor(starts_padded, dtype=torch.int32, device=device),
        num_accepted_tokens=torch.ones((n,), dtype=torch.int32, device=device),
        state_indices=state_indices.to(device),
        num_seqs=torch.tensor([len(lengths)], dtype=torch.int32, device=device),
        num_tokens=torch.tensor([live_tokens], dtype=torch.int32, device=device),
        output=torch.empty((m, h, 128), dtype=torch.bfloat16, device=device),
    )
    if caps.is_kda:
        common["raw_g"] = (
            (torch.randn((m, h, 128), generator=gen) * 0.5)
            .to(torch.bfloat16)
            .to(device)
        )
        common["raw_beta"] = (
            (torch.randn((m, h), generator=gen) * 0.5).to(torch.bfloat16).to(device)
        )
        common["dt_bias"] = (
            (torch.randn((h, 128), generator=gen) * 0.2).to(torch.float32).to(device)
        )
    else:
        common["a"] = (
            (torch.randn((m, h), generator=gen) * 0.5).to(torch.bfloat16).to(device)
        )
        common["b"] = (
            (torch.randn((m, h), generator=gen) * 0.5).to(torch.bfloat16).to(device)
        )
        common["dt_bias"] = (
            (torch.randn((h,), generator=gen) * 0.2).to(torch.bfloat16).to(device)
        )
    return common


@torch.inference_mode()
@pytest.mark.parametrize(
    ("state_dtype", "columns", "lengths"),
    [
        (torch.bfloat16, 1, (1, 1, 1, 1)),
        (torch.float32, 1, (1, 1, 1, 1)),
        (torch.bfloat16, 4, (4, 2, 3, 1)),
    ],
)
def test_qwen_scalar_gdn_evict_state_bit_exact_sass_and_cudagraph(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    state_dtype: torch.dtype,
    columns: int,
    lengths: tuple[int, ...],
) -> None:
    """Verify bit-exact parity, STACK:0, +0 REG, and LDG.E.EF/STG.E.EF SASS for Qwen GDN."""
    device = require_b12x()
    pytest.importorskip("cutlass")
    pytest.importorskip("cuda.bindings.driver")
    from b12x._lib.compiler import clear_compile_cache
    from b12x.sequence.gdn_decode import _cute_kernels
    from tests.experimental.b12x.test_sm120_decode_pdl import (
        _extract_em_cuda_cubins,
        _find_cuobjdump,
    )

    cuobjdump = _find_cuobjdump()
    if cuobjdump is None:
        pytest.skip("cuobjdump not found")

    caps = gdn.Caps(
        device=device,
        max_tokens=len(lengths) * columns,
        max_seqs=len(lengths),
        max_state_slots=len(lengths) * columns + 4,
        key_heads=4,
        value_heads=8,
        state_index_columns=columns,
        state_dtype=state_dtype,
        gate_activation="silu",
        decay_mode="scalar_gdn",
        null_state_index=0,
    )
    base_tensors = _make_gpu_tensors(
        device,
        caps,
        lengths,
        seed=200 + columns + (0 if state_dtype == torch.bfloat16 else 10),
    )
    init_state = base_tensors["recurrent_state"].clone()

    ref_state = init_state.clone()
    expected = gdn.reference.decode(
        mixed_qkv=base_tensors["mixed_qkv"],
        a=base_tensors["a"],
        b=base_tensors["b"],
        z=base_tensors["z"],
        A_log=base_tensors["A_log"],
        dt_bias=base_tensors["dt_bias"],
        norm_weight=base_tensors["norm_weight"],
        recurrent_state=ref_state,
        query_start_loc=base_tensors["query_start_loc"],
        num_accepted_tokens=base_tensors["num_accepted_tokens"],
        state_indices=base_tensors["state_indices"],
        num_seqs=base_tensors["num_seqs"],
        num_tokens=base_tensors["num_tokens"],
        key_heads=caps.key_heads,
        value_heads=caps.value_heads,
        gate_activation=caps.gate_activation,
        qk_l2norm=caps.qk_l2norm,
        null_state_index=caps.null_state_index,
        eps=1.0e-6,
    )

    results: dict[bool, tuple[torch.Tensor, torch.Tensor, int, int, int]] = {}
    try:
        for evict in (False, True):
            sub_cache = tmp_path / f"cache_evict_{int(evict)}"
            sub_cache.mkdir(parents=True, exist_ok=True)
            monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(sub_cache))
            clear_compile_cache()
            _preparation.compile_decode.cache_clear()
            _cute_kernels.clear_packed_recurrent_qwen_cache()

            tensors = {k: v.clone() for k, v in base_tensors.items()}
            inv = gdn.invocation_from_tensors(caps, **tensors)
            decl = gdn.plan(
                caps,
                invocation=inv,
                override=GdnConfig(
                    backend="cutedsl", recurrent_block_v=32, evict_state=evict
                ),
            )
            scratch = torch.empty(
                decl.memory_requirements().scratch_nbytes,
                dtype=torch.uint8,
                device=device,
            )

            def _make_pc(t=tensors, sc=scratch):
                def _pc(state):
                    s0 = t["recurrent_state"].clone()
                    b = state.bind(scratch=sc, **t)
                    return PreparedCall(
                        run=lambda: state.run(b),
                        restore=lambda: t["recurrent_state"].copy_(s0),
                    )

                return _pc

            session = PreparationSession(
                device=device, autotune=False, compile_workers=1
            )
            prep = None
            graph = torch.cuda.CUDAGraph()
            try:
                prep = session.prepare(
                    (decl.request(name="gdn", prepare_call=_make_pc()),)
                )
                binding = gdn.bind(prep.plans["gdn"], scratch=scratch, **tensors)
                tensors["recurrent_state"].copy_(init_state)
                tensors["output"].fill_(float("nan"))
                gdn.run(binding, eps=1.0e-6)
                torch.cuda.synchronize(device)
                eager_out = tensors["output"].clone()
                eager_state = tensors["recurrent_state"].clone()

                tensors["recurrent_state"].copy_(init_state)
                with session.capture(), torch.cuda.graph(graph):
                    gdn.run(binding, eps=1.0e-6)
                tensors["recurrent_state"].copy_(init_state)
                tensors["output"].fill_(float("nan"))
                graph.replay()
                torch.cuda.synchronize(device)
                assert torch.equal(tensors["output"], eager_out)
                assert torch.equal(tensors["recurrent_state"], eager_state)
            finally:
                graph.reset()
                if prep is not None:
                    prep.close()
                session.close()

            # Inspect recurrent cubin (largest REG / non-norm kernel) in sub_cache.
            objs = sorted(sub_cache.rglob("*.o"))
            assert len(objs) == 2
            rec_regs: list[int] = []
            ldg_ef_total = 0
            stg_ef_total = 0
            for obj in objs:
                for idx, cubin in enumerate(_extract_em_cuda_cubins(obj)):
                    cubin_path = sub_cache / f"{obj.stem}_{idx}.cubin"
                    cubin_path.write_bytes(cubin)
                    res = subprocess.check_output(
                        [cuobjdump, "--dump-resource-usage", str(cubin_path)],
                        text=True,
                    )
                    assert "STACK:0" in res, f"Stack spill in {obj.name}:\n{res}"
                    sass = subprocess.check_output(
                        [cuobjdump, "--dump-sass", str(cubin_path)], text=True
                    )
                    ldg_ef = sass.count("LDG.E.EF")
                    stg_ef = sass.count("STG.E.EF")
                    ldg_ef_total += ldg_ef
                    stg_ef_total += stg_ef
                    if (
                        "PackedRecurrentQwenKernel" in res
                        or "PackedRecurrentQwenKernel" in sass
                    ):
                        m = re.search(r"REG:(\d+)", res)
                        assert m is not None
                        rec_regs.append(int(m.group(1)))
            assert len(rec_regs) == 1
            results[evict] = (
                eager_out,
                eager_state,
                rec_regs[0],
                ldg_ef_total,
                stg_ef_total,
            )

        out_f, state_f, reg_f, ldg_f, stg_f = results[False]
        out_t, state_t, reg_t, ldg_t, stg_t = results[True]

        assert ldg_f == 0 and stg_f == 0
        assert ldg_t > 0 and stg_t > 0
        assert reg_t <= reg_f, (
            f"Unexpected register growth: evict=True {reg_t} > evict=False {reg_f}"
        )
        assert torch.equal(out_t, out_f)
        assert torch.equal(state_t, state_f)
        assert torch.equal(state_t[0], init_state[0])  # null slot untouched
        torch.testing.assert_close(out_t, expected, rtol=1e-2, atol=2e-2)
        torch.testing.assert_close(state_t, ref_state, rtol=1e-2, atol=1e-2)
    finally:
        clear_compile_cache()
        _preparation.compile_decode.cache_clear()
        _cute_kernels.clear_packed_recurrent_qwen_cache()


@torch.inference_mode()
@pytest.mark.parametrize("block_v", (16, 32))
@pytest.mark.parametrize("columns,lengths", [(1, (1, 1, 1, 1)), (4, (4, 2, 3, 1))])
def test_kda_triton_evict_state_bit_exact_and_cudagraph(
    block_v: int,
    columns: int,
    lengths: tuple[int, ...],
) -> None:
    """Verify bit-exact parity between evict_state=False and True on Triton KDA decode."""
    device = require_b12x()
    caps = gdn.Caps(
        device=device,
        max_tokens=len(lengths) * columns,
        max_seqs=len(lengths),
        max_state_slots=len(lengths) * columns + 4,
        key_heads=4,
        value_heads=4,
        state_index_columns=columns,
        state_dtype=torch.float32,
        gate_activation="sigmoid",
        decay_mode="kda",
        null_state_index=0,
        recover_speculative_state=False,
    )
    base_tensors = _make_gpu_tensors(
        device, caps, lengths, seed=400 + block_v + columns
    )
    init_state = base_tensors["recurrent_state"].clone()

    ref_state = init_state.clone()
    expected = gdn.reference.decode_kda(
        mixed_qkv=base_tensors["mixed_qkv"],
        raw_g=base_tensors["raw_g"],
        raw_beta=base_tensors["raw_beta"],
        z=base_tensors["z"],
        A_log=base_tensors["A_log"],
        dt_bias=base_tensors["dt_bias"],
        norm_weight=base_tensors["norm_weight"],
        recurrent_state=ref_state,
        query_start_loc=base_tensors["query_start_loc"],
        num_accepted_tokens=base_tensors["num_accepted_tokens"],
        state_indices=base_tensors["state_indices"],
        num_seqs=base_tensors["num_seqs"],
        num_tokens=base_tensors["num_tokens"],
        heads=caps.value_heads,
        qk_l2norm=caps.qk_l2norm,
        null_state_index=caps.null_state_index,
        eps=1.0e-6,
    )

    outputs: dict[bool, tuple[torch.Tensor, torch.Tensor]] = {}
    for evict in (False, True):
        tensors = {k: v.clone() for k, v in base_tensors.items()}
        inv = gdn.invocation_from_tensors(caps, **tensors)
        decl = gdn.plan(
            caps,
            invocation=inv,
            override=GdnConfig(
                backend="triton", recurrent_block_v=block_v, evict_state=evict
            ),
        )
        scratch = torch.empty(
            decl.memory_requirements().scratch_nbytes,
            dtype=torch.uint8,
            device=device,
        )

        def _make_pc(t=tensors, sc=scratch):
            def _pc(state):
                s0 = t["recurrent_state"].clone()
                b = state.bind_kda(scratch=sc, **t)
                return PreparedCall(
                    run=lambda: state.run(b),
                    restore=lambda: t["recurrent_state"].copy_(s0),
                )

            return _pc

        session = PreparationSession(device=device, autotune=False, compile_workers=1)
        prep = None
        graph = torch.cuda.CUDAGraph()
        try:
            prep = session.prepare((decl.request(name="kda", prepare_call=_make_pc()),))
            binding = gdn.bind_kda(prep.plans["kda"], scratch=scratch, **tensors)
            tensors["recurrent_state"].copy_(init_state)
            tensors["output"].fill_(float("nan"))
            gdn.run_kda(binding, eps=1.0e-6)
            torch.cuda.synchronize(device)
            eager_out = tensors["output"].clone()
            eager_state = tensors["recurrent_state"].clone()

            tensors["recurrent_state"].copy_(init_state)
            with session.capture(), torch.cuda.graph(graph):
                gdn.run_kda(binding, eps=1.0e-6)
            tensors["recurrent_state"].copy_(init_state)
            tensors["output"].fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize(device)
            assert torch.equal(tensors["output"], eager_out)
            assert torch.equal(tensors["recurrent_state"], eager_state)
            outputs[evict] = (eager_out, eager_state)
        finally:
            graph.reset()
            if prep is not None:
                prep.close()
            session.close()

    out_f, state_f = outputs[False]
    out_t, state_t = outputs[True]
    assert torch.equal(out_t, out_f)
    assert torch.equal(state_t, state_f)
    assert torch.equal(state_t[0], init_state[0])
    torch.testing.assert_close(out_t, expected, rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(state_t, ref_state, rtol=1e-4, atol=1e-4)


@torch.inference_mode()
def test_kda_triton_evict_state_emits_evict_first_ptx(
    tmp_path: pathlib.Path,
) -> None:
    """Verify Triton KDA decode emits L2::evict_first PTX and EF SASS only when evict_state=True."""
    import shutil

    device = require_b12x()
    caps = gdn.Caps(
        device=device,
        max_tokens=4,
        max_seqs=4,
        max_state_slots=8,
        key_heads=4,
        value_heads=4,
        state_index_columns=1,
        state_dtype=torch.float32,
        gate_activation="sigmoid",
        decay_mode="kda",
        null_state_index=0,
        recover_speculative_state=False,
    )
    t = _make_gpu_tensors(device, caps, (1, 1, 1, 1), seed=777)
    inv = gdn.invocation_from_tensors(caps, **t)
    query = gdn.plan(caps, invocation=inv).query
    query_payload = _preparation._compile_query_payload(query)
    cuobjdump = shutil.which("cuobjdump") or (
        "/usr/local/cuda/bin/cuobjdump"
        if os.path.exists("/usr/local/cuda/bin/cuobjdump")
        else None
    )

    ptx_evict_counts: dict[bool, int] = {}
    sass_ef_counts: dict[bool, tuple[int, int]] = {}
    for evict in (False, True):
        cfg = GdnConfig(backend="triton", recurrent_block_v=32, evict_state=evict)
        programs = _preparation.compile_decode(
            query_payload, FrozenMapping(TUNING.encode_config(cfg)), device.index
        )
        compiled = programs["recurrent"]
        ptx = compiled.asm["ptx"]
        ptx_evict_counts[evict] = ptx.count("L2::evict_first")
        if cuobjdump is not None and "cubin" in compiled.asm:
            cubin_path = tmp_path / f"kda_evict_{int(evict)}.cubin"
            cubin_path.write_bytes(compiled.asm["cubin"])
            sass = subprocess.check_output(
                [cuobjdump, "--dump-sass", str(cubin_path)], text=True
            )
            res = subprocess.check_output(
                [cuobjdump, "--dump-resource-usage", str(cubin_path)], text=True
            )
            assert "STACK:0" in res, f"Unexpected KDA stack usage:\n{res}"
            ldg_ef = len(re.findall(r"\bLDG\.E(?:\.[A-Z0-9]+)*\.EF\b", sass))
            stg_ef = len(re.findall(r"\bSTG\.E(?:\.[A-Z0-9]+)*\.EF\b", sass))
            sass_ef_counts[evict] = (ldg_ef, stg_ef)

    assert ptx_evict_counts[False] == 0
    assert ptx_evict_counts[True] > 0
    if sass_ef_counts:
        assert sass_ef_counts[False] == (0, 0)
        assert sass_ef_counts[True][0] > 0 and sass_ef_counts[True][1] > 0


@torch.inference_mode()
@pytest.mark.parametrize("decay_mode", ("scalar_gdn", "kda"))
def test_preparation_session_autotunes_evict_state_end_to_end(
    tmp_path: pathlib.Path,
    decay_mode: str,
) -> None:
    """PreparationSession(autotune=True) races evict_state and captures cleanly."""
    device = require_b12x()
    kda = decay_mode == "kda"
    caps = gdn.Caps(
        device=device,
        max_tokens=4,
        max_seqs=4,
        max_state_slots=10,
        key_heads=4,
        value_heads=4 if kda else 8,
        state_index_columns=1,
        state_dtype=torch.float32 if kda else torch.bfloat16,
        gate_activation="sigmoid" if kda else "silu",
        decay_mode=decay_mode,
        null_state_index=0,
        recover_speculative_state=False,
    )
    tensors = _make_gpu_tensors(device, caps, (1, 1, 1, 1), seed=700 + int(kda))
    init_state = tensors["recurrent_state"].clone()
    inv = gdn.invocation_from_tensors(caps, **tensors)
    decl = gdn.plan(caps, invocation=inv)
    scratch = torch.empty(
        decl.memory_requirements().scratch_nbytes, dtype=torch.uint8, device=device
    )

    def _make_call(state):
        b = (
            state.bind_kda(scratch=scratch, **tensors)
            if kda
            else state.bind(scratch=scratch, **tensors)
        )
        return PreparedCall(
            run=lambda: state.run(b),
            produce=lambda: tensors["recurrent_state"].copy_(init_state),
            restore=lambda: tensors["recurrent_state"].copy_(init_state),
            output=b.output,
        )

    session = PreparationSession(
        device=device,
        autotune=True,
        compile_workers=1,
        cache_dir=tmp_path / f"sel_{decay_mode}",
    )
    prep = None
    graph = torch.cuda.CUDAGraph()
    try:
        prep = session.prepare(
            (
                decl.request(
                    name=f"gdn_{decay_mode}",
                    prepare_call=_make_call,
                    benchmark_call=_make_call,
                ),
            )
        )
        selection = prep.selections[f"gdn_{decay_mode}"]
        assert selection.source == "tuned"
        assert isinstance(selection.config, GdnConfig)
        assert isinstance(selection.config.evict_state, bool)
        assert prep.plans[f"gdn_{decay_mode}"].prepared.owners == ()

        binding = (
            gdn.bind_kda(prep.plans[f"gdn_{decay_mode}"], scratch=scratch, **tensors)
            if kda
            else gdn.bind(prep.plans[f"gdn_{decay_mode}"], scratch=scratch, **tensors)
        )
        tensors["recurrent_state"].copy_(init_state)
        with session.capture(), torch.cuda.graph(graph):
            if kda:
                gdn.run_kda(binding)
            else:
                gdn.run(binding)
        session.freeze()
        tensors["recurrent_state"].copy_(init_state)
        tensors["output"].fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize(device)
        assert torch.isfinite(tensors["output"]).all()
        assert torch.equal(tensors["recurrent_state"][0], init_state[0])
    finally:
        graph.reset()
        if prep is not None:
            prep.close()
        session.close()
