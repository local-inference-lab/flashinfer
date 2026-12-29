"""CPU contract, wave-aware tuning, PDL, L2::evict_first, v4 commit-load, and GPU edge-case tests for GDP decode."""

from __future__ import annotations

import ast
import pathlib
import subprocess
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from b12x.preparation import (
    AutotuneEffort,
    DeviceIdentity,
    FrozenMapping,
    PreparationSession,
    PreparedCall,
    autotune_effort,
)
from b12x.sequence import gdp_decode
from b12x.sequence.gdp_decode._preparation import _compile_query_payload
from b12x.sequence.gdp_decode._tuning import (
    BACKEND,
    BLOCK_V_CHOICES,
    ROWS_PER_THREAD_CHOICES,
    TUNING,
    GdpDecodeConfig,
    GdpDecodeQuery,
    _tile_geometry_valid,
)

from ..conftest import require_b12x

_SM121_48 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
_SM121_40 = DeviceIdentity("nvidia", (12, 1), 40, "NVIDIA GB10 40SM")
_SM120_5090 = DeviceIdentity("nvidia", (12, 0), 170, "NVIDIA GeForce RTX 5090")
_SM120_PRO6000 = DeviceIdentity("nvidia", (12, 0), 188, "NVIDIA RTX PRO 6000 Blackwell")
_SM120_PRO5000 = DeviceIdentity("nvidia", (12, 0), 110, "NVIDIA RTX PRO 5000")
_SM103 = DeviceIdentity("nvidia", (10, 3), 148, "NVIDIA B300")
_SM89 = DeviceIdentity("nvidia", (8, 9), 128, "NVIDIA L40S")

_KERNEL_PATH = (
    pathlib.Path(__file__).resolve().parents[4]
    / "flashinfer"
    / "experimental"
    / "b12x"
    / "sequence"
    / "gdp_decode"
    / "_cute_kernels.py"
)


def _query(
    *,
    heads: int = 20,
    num_householder: int = 3,
    max_seqs: int = 1,
    max_width: int = 1,
    recover_speculative_state: bool = False,
    autotune_effort_level: str = "default",
) -> GdpDecodeQuery:
    return GdpDecodeQuery(
        heads=heads,
        num_householder=num_householder,
        max_seqs=max_seqs,
        max_tokens=max_seqs * max_width,
        max_width=max_width,
        max_state_slots=max_seqs + 2,
        recover_speculative_state=recover_speculative_state,
        null_state_index=-1,
        autotune_effort=autotune_effort_level,
    )


def test_block_v_and_rows_per_thread_constants_and_geometry_rules() -> None:
    assert BLOCK_V_CHOICES == (8, 16, 32, 64)
    assert ROWS_PER_THREAD_CHOICES == (1, 2)
    assert TUNING.query_schema_version == 23
    assert TUNING.config_schema_version == 23
    assert TUNING.candidate_contract_version == 2

    legal = {(8, 1), (16, 1), (16, 2), (32, 1), (32, 2), (64, 1), (64, 2)}
    for bv in BLOCK_V_CHOICES:
        for rpt in ROWS_PER_THREAD_CHOICES:
            assert _tile_geometry_valid(bv, rpt) == ((bv, rpt) in legal)
    assert not _tile_geometry_valid(8, 2)
    assert not _tile_geometry_valid(128, 2)
    assert not _tile_geometry_valid(64, 4)


@pytest.mark.parametrize("recover_speculative_state", (False, True))
def test_sm121_48sm_mistral5_flash_tp2_wave_defaults(
    recover_speculative_state: bool,
) -> None:
    # W=1..3 retains block_v=16 + PDL on SM121 (avoids single-launch latency regression).
    for w in (1, 2, 3):
        q = _query(
            heads=20,
            num_householder=3,
            max_seqs=1,
            max_width=w,
            recover_speculative_state=recover_speculative_state,
        )
        assert TUNING.default_config(q, _SM121_48) == GdpDecodeConfig(
            backend=BACKEND, block_v=16, rows_per_thread=1, use_pdl=True
        )

    # W=4..8 promotes heads=20 single-request wave cliff (80 -> 40 CTAs) to block_v=32 + PDL.
    for w in (4, 5, 6, 8):
        q = _query(
            heads=20,
            num_householder=3,
            max_seqs=1,
            max_width=w,
            recover_speculative_state=recover_speculative_state,
        )
        cfg = TUNING.default_config(q, _SM121_48)
        assert cfg == GdpDecodeConfig(
            backend=BACKEND, block_v=32, rows_per_thread=1, use_pdl=True
        )
        TUNING.validate_config(q, cfg, _SM121_48)
        # Compact 40-SM SM121 SKU also fits block_v=32 (40 CTAs == 40 SMs = 1 wave).
        assert TUNING.default_config(q, _SM121_40) == cfg

        # Wrapped DetectedDevice-style objects unwrap .identity cleanly and fail closed on bad sm_count.
        wrapped = SimpleNamespace(identity=_SM121_48)
        assert TUNING.default_config(q, wrapped) == cfg

    wrapped_bad_sm = SimpleNamespace(
        identity=SimpleNamespace(compute_capability=(12, 1), sm_count=True)
    )
    assert TUNING.default_config(
        _query(heads=20, max_seqs=1, max_width=4), wrapped_bad_sm
    ) == GdpDecodeConfig(backend=BACKEND, block_v=16, rows_per_thread=1, use_pdl=True)


@pytest.mark.parametrize("device", (_SM120_5090, _SM120_PRO6000))
def test_sm120_high_sm_defaults_preserved_with_pdl(device: DeviceIdentity) -> None:
    # B=1, W=1, heads=20, non-recovery: block_v=8 launches 160 CTAs (1 wave on 170/188 SMs).
    q_dec = _query(heads=20, max_seqs=1, max_width=1, recover_speculative_state=False)
    assert TUNING.default_config(q_dec, device) == GdpDecodeConfig(
        backend=BACKEND, block_v=8, rows_per_thread=1, use_pdl=True
    )

    # B=1, W=4, heads=20, verify: block_v=16 + PDL (autotune races (8,1)/(16,1)/(32,1)/(32,2)/(64,2)).
    q_ver = _query(heads=20, max_seqs=1, max_width=4, recover_speculative_state=True)
    assert TUNING.default_config(q_ver, device) == GdpDecodeConfig(
        backend=BACKEND, block_v=16, rows_per_thread=1, use_pdl=True
    )

    # B=1, heads=40: block_v=16 launches 160 CTAs (1 wave on 170/188 SMs).
    q_40 = _query(heads=40, max_seqs=1, max_width=1, recover_speculative_state=False)
    assert TUNING.default_config(q_40, device) == GdpDecodeConfig(
        backend=BACKEND, block_v=16, rows_per_thread=1, use_pdl=True
    )


def test_pdl_arch_gating_and_config_validation() -> None:
    q = _query(heads=20, max_seqs=1, max_width=4)

    # SM90+ defaults to use_pdl=True and accepts both True and False.
    for dev in (_SM121_48, _SM120_5090, _SM120_PRO6000, _SM103, None):
        cfg = TUNING.default_config(q, dev)
        assert cfg.use_pdl is True
        TUNING.validate_config(q, cfg, dev)
        TUNING.validate_config(q, replace(cfg, use_pdl=False), dev)

    # Pre-SM90 (SM89) defaults to use_pdl=False and rejects use_pdl=True.
    cfg_sm89 = TUNING.default_config(q, _SM89)
    assert cfg_sm89.use_pdl is False
    TUNING.validate_config(q, cfg_sm89, _SM89)
    with pytest.raises(ValueError, match="compute capability >= 9.0"):
        TUNING.validate_config(q, replace(cfg_sm89, use_pdl=True), _SM89)

    # Invalid geometry and bad types rejected cleanly.
    with pytest.raises(ValueError, match="invalid GDP decode geometry"):
        TUNING.validate_config(
            q, GdpDecodeConfig(block_v=8, rows_per_thread=2, use_pdl=False), _SM121_48
        )
    with pytest.raises(TypeError, match="boolean"):
        GdpDecodeConfig.from_config(
            FrozenMapping(
                {
                    "backend": BACKEND,
                    "block_v": 32,
                    "rows_per_thread": 1,
                    "use_pdl": 1,
                }
            )
        )
    with pytest.raises(TypeError, match="integer"):
        GdpDecodeConfig.from_config(
            FrozenMapping(
                {
                    "backend": BACKEND,
                    "block_v": 32,
                    "rows_per_thread": True,
                    "use_pdl": False,
                }
            )
        )
    with pytest.raises(ValueError, match="autotune_effort"):
        TUNING.validate_query(_query(autotune_effort_level="bogus"), _SM121_48)


@pytest.mark.parametrize(
    "device", (_SM121_48, _SM120_5090, _SM120_PRO6000, _SM120_PRO5000, _SM89, None)
)
@pytest.mark.parametrize("max_seqs", (1, 4, 16, 32))
def test_autotune_effort_tiers_and_override_iteration(
    device: DeviceIdentity | None, max_seqs: int
) -> None:
    q_off = _query(
        heads=20, max_seqs=max_seqs, max_width=4, autotune_effort_level="off"
    )
    q_def = _query(
        heads=20, max_seqs=max_seqs, max_width=4, autotune_effort_level="default"
    )
    q_aud = _query(
        heads=20, max_seqs=max_seqs, max_width=4, autotune_effort_level="audit"
    )

    assert type(q_def.autotune_effort) is str
    assert TUNING.encode_query(q_off) != TUNING.encode_query(q_def)
    assert TUNING.encode_query(q_def) != TUNING.encode_query(q_aud)
    assert _compile_query_payload(q_off) == _compile_query_payload(q_def)
    assert _compile_query_payload(q_def) == _compile_query_payload(q_aud)
    assert "autotune_effort" not in _compile_query_payload(q_def)

    default_cfg = TUNING.default_config(q_def, device)

    off_choices = {cfg for _, cfg in TUNING.choices(q_off, device)}
    def_choices = {cfg for _, cfg in TUNING.choices(q_def, device)}
    aud_choices = {cfg for _, cfg in TUNING.choices(q_aud, device)}

    assert off_choices == {default_cfg}
    assert default_cfg in def_choices
    assert def_choices.issubset(aud_choices)

    # All 5 measured SM120/SM121 winners — including (8, 1) — are reachable in effort="default".
    expected_default_pairs = {(8, 1), (16, 1), (32, 1), (32, 2), (64, 2)}
    assert def_choices == {
        GdpDecodeConfig(block_v=bv, rows_per_thread=rpt, use_pdl=default_cfg.use_pdl)
        for bv, rpt in expected_default_pairs
    }

    # SF-1: AutotuneEffort.OFF does NOT collapse ParameterSpace — overrides iterate cleanly
    # and lifting autotune_effort to AUDIT restores the full audit candidate space.
    non_default = GdpDecodeConfig(
        block_v=64, rows_per_thread=2, use_pdl=default_cfg.use_pdl
    )
    iterated = list(
        TUNING.iterate(TUNING.configure(q_off, device=device, override=non_default))
    )
    assert [cfg for _, cfg in iterated] == [non_default]

    off_space = TUNING.parameter_space(q_off, device)
    lifted = replace(off_space, autotune_effort=AutotuneEffort.AUDIT)
    expected_audit_count = (
        7 if (device is not None and device.compute_capability[0] < 9) else 14
    )
    assert len(list(lifted.configurations())) == expected_audit_count
    assert len(aud_choices) == expected_audit_count


def test_plan_captures_autotune_effort_and_strips_it_from_compile_jobs() -> None:
    pytest.importorskip("cuda")
    caps = gdp_decode.Caps(
        device=torch.device("cuda", 0),
        heads=20,
        num_householder=3,
        max_seqs=1,
        max_tokens=4,
        max_width=4,
        max_state_slots=4,
        recover_speculative_state=True,
        null_state_index=-1,
    )
    with autotune_effort("default"):
        p_def = gdp_decode.plan(caps)
    with autotune_effort("audit"):
        p_aud = gdp_decode.plan(caps)
    assert p_def.query.autotune_effort == "default"
    assert p_aud.query.autotune_effort == "audit"
    assert type(p_def.query.autotune_effort) is str

    cfg = GdpDecodeConfig(block_v=64, rows_per_thread=2, use_pdl=True)
    (job_def,) = p_def._compile_jobs(cfg, _SM121_48)
    (job_aud,) = p_aud._compile_jobs(cfg, _SM121_48)
    assert job_def.args == job_aud.args
    assert "autotune_effort" not in job_def.args[0]
    assert job_def.args[1] == {
        "backend": BACKEND,
        "block_v": 64,
        "rows_per_thread": 2,
        "use_pdl": True,
    }


def test_kernel_classes_geometry_and_validation() -> None:
    pytest.importorskip("cuda")
    from b12x.sequence.gdp_decode._cute_kernels import (
        _GdpCommitKernel,
        _GdpDecodeKernel,
        _GdpMultiLayerCommitKernel,
    )

    for bv, rpt, expected_threads in (
        (8, 1, 64),
        (16, 1, 128),
        (16, 2, 64),
        (32, 1, 256),
        (32, 2, 128),
        (64, 1, 512),
        (64, 2, 256),
    ):
        dk = _GdpDecodeKernel(
            heads=20,
            num_householder=3,
            max_width=4,
            block_v=bv,
            rows_per_thread=rpt,
            use_pdl=True,
            qk_l2norm=True,
            fused_gate=True,
            recover_speculative_state=True,
            null_state_index=-1,
        )
        ck = _GdpCommitKernel(
            heads=20,
            num_householder=3,
            max_width=4,
            block_v=bv,
            rows_per_thread=rpt,
            use_pdl=True,
            null_state_index=-1,
        )
        mk = _GdpMultiLayerCommitKernel(
            heads=20,
            num_householder=3,
            max_width=4,
            block_v=bv,
            rows_per_thread=rpt,
            use_pdl=True,
            null_state_index=-1,
        )
        for k in (dk, ck, mk):
            assert k.threads == expected_threads
            assert k.active_rows == bv // rpt
            assert k.tiles_v == 64 // bv
            assert k.use_pdl is True

    for cls in (_GdpDecodeKernel, _GdpCommitKernel, _GdpMultiLayerCommitKernel):
        kwargs = {
            "heads": 20,
            "num_householder": 3,
            "max_width": 4,
            "block_v": 8,
            "rows_per_thread": 2,
            "null_state_index": -1,
        }
        if cls is _GdpDecodeKernel:
            kwargs.update(
                qk_l2norm=True, fused_gate=True, recover_speculative_state=False
            )
        with pytest.raises(ValueError, match="invalid GDP"):
            cls(**kwargs)


def test_pdl_sync_and_compile_spec_v3_source_contract() -> None:
    """AST audit for PDL wait/sync/signal order, SM90+ arch guard, and compile spec v3."""
    src = _KERNEL_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(_KERNEL_PATH))

    def _find_method(cls_name: str, method_name: str) -> str:
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name == cls_name:
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and item.name == method_name:
                        return ast.get_source_segment(src, item) or ""
        raise AssertionError(f"{cls_name}.{method_name} not found")

    for cls_name in (
        "_GdpDecodeKernel",
        "_GdpCommitKernel",
        "_GdpMultiLayerCommitKernel",
    ):
        call_src = _find_method(cls_name, "__call__")
        assert "use_pdl=self.use_pdl" in call_src

        kern_src = _find_method(cls_name, "kernel")
        wait_idx = kern_src.find("griddepcontrol_wait()")
        num_seqs_idx = kern_src.find("num_seqs[")
        assert wait_idx != -1, f"missing griddepcontrol_wait in {cls_name}"
        assert num_seqs_idx != -1
        assert wait_idx < num_seqs_idx, (
            f"griddepcontrol_wait must precede global reads in {cls_name}"
        )
        # SF-2: every griddepcontrol_launch_dependents() is immediately preceded by sync_threads().
        lines = [ln.strip() for ln in kern_src.splitlines() if ln.strip()]
        dep_indices = [
            i
            for i, ln in enumerate(lines)
            if "griddepcontrol_launch_dependents()" in ln
        ]
        assert dep_indices, f"missing griddepcontrol_launch_dependents in {cls_name}"
        for idx in dep_indices:
            assert idx > 0 and "cute.arch.sync_threads()" in lines[idx - 1], (
                f"expected cute.arch.sync_threads() directly before "
                f"griddepcontrol_launch_dependents() in {cls_name}"
            )

    # Compile-time SM arch guard and compile-spec v3 bumps.
    assert "sm_version >= 90" in src
    assert '"sequence.gdp_decode.recurrent", 3,' in src
    assert '"sequence.gdp_decode.commit", 3,' in src
    assert '"sequence.gdp_decode.multi_layer_commit", 3,' in src


@pytest.mark.parametrize("rows_per_thread", (1, 2))
@torch.no_grad()
def test_gpu_worst_case_block_v64_w8_h4_parity_and_zero_spill(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
    rows_per_thread: int,
) -> None:
    """SF-3: verify worst-case (block_v=64, W=8, H=4, v_vals[32]) parity and STACK:0."""
    device = require_b12x()
    import b12x._lib.compiler as b12x_comp
    from b12x.sequence.gdp_decode import _cute_kernels as ck
    from tests.experimental.b12x.test_sm120_decode_pdl import (
        _extract_em_cuda_cubins,
        _find_cuobjdump,
    )

    heads, num_householder, batch, width = 8, 4, 2, 8
    tokens, slots = batch * width, batch + 2
    gen = torch.Generator(device=device).manual_seed(8840 + rows_per_thread)
    caps = gdp_decode.Caps(
        device=device,
        max_tokens=tokens,
        max_seqs=batch,
        max_state_slots=slots,
        heads=heads,
        num_householder=num_householder,
        max_width=width,
        recover_speculative_state=True,
        null_state_index=-1,
    )
    state_init = (
        torch.randn((slots, heads, 64, 128), device=device, generator=gen) * 0.1
    )
    tensors = {
        "q": (
            torch.randn((tokens, heads, 128), device=device, generator=gen) * 0.25
        ).to(torch.bfloat16),
        "k": (
            torch.randn(
                (tokens, heads, num_householder, 128), device=device, generator=gen
            )
            * 0.25
        ).to(torch.bfloat16),
        "v": (
            torch.randn(
                (tokens, heads, num_householder, 64), device=device, generator=gen
            )
            * 0.25
        ).to(torch.bfloat16),
        "a": (torch.randn((tokens, heads), device=device, generator=gen) * 0.3).to(
            torch.bfloat16
        ),
        "b": (
            torch.randn((tokens, heads, num_householder), device=device, generator=gen)
            * 0.3
        ).to(torch.bfloat16),
        "A_log": torch.randn((heads,), device=device, generator=gen) * 0.2,
        "dt_bias": torch.randn((heads,), device=device, generator=gen) * 0.2,
        "recurrent_state": state_init.clone(),
        "query_start_loc": torch.arange(
            0, tokens + 1, width, dtype=torch.int32, device=device
        ),
        "state_indices": torch.tensor([0, 1], dtype=torch.int32, device=device),
        "num_seqs": torch.tensor([batch], dtype=torch.int32, device=device),
        "num_tokens": torch.tensor([tokens], dtype=torch.int32, device=device),
        "output": torch.full(
            (tokens, heads, 64), float("nan"), dtype=torch.bfloat16, device=device
        ),
        "delta_cache": torch.empty(
            (batch, heads, width, num_householder, 64),
            dtype=torch.float32,
            device=device,
        ),
        "k_cache": torch.empty(
            (batch, heads, width, num_householder, 128),
            dtype=torch.float32,
            device=device,
        ),
        "decay_cache": torch.empty(
            (batch, heads, width), dtype=torch.float32, device=device
        ),
    }

    def _run_cfg(cfg: GdpDecodeConfig):
        tensors["recurrent_state"].copy_(state_init)
        tensors["output"].fill_(float("nan"))
        decl = gdp_decode.plan(
            caps, invocation=gdp_decode.invocation_from_tensors(**tensors), override=cfg
        )

        def _prep(st):
            (sp,) = st.layout.scratch_specs()
            tensors["scratch"] = torch.empty(sp.shape, dtype=sp.dtype, device=sp.device)
            b = st.bind(**tensors)
            return PreparedCall(run=lambda: st.run(b))

        with PreparationSession(device=device, autotune=False, compile_workers=0) as s:
            with s.prepare((decl.request(name="w8h4", prepare_call=_prep),)):
                b = gdp_decode.bind(decl, **tensors)
                tensors["recurrent_state"].copy_(state_init)
                gdp_decode.run(b)
                cb = gdp_decode.bind_commit(
                    decl,
                    scratch=tensors["scratch"],
                    recurrent_state=tensors["recurrent_state"],
                    delta_cache=tensors["delta_cache"],
                    k_cache=tensors["k_cache"],
                    decay_cache=tensors["decay_cache"],
                    source_state_indices=tensors["state_indices"],
                    accepted_lens=torch.tensor(
                        [width, width], dtype=torch.int32, device=device
                    ),
                    num_seqs=tensors["num_seqs"],
                )
                gdp_decode.run_commit(cb)
                torch.cuda.synchronize(device)
                return tensors["output"].clone(), tensors["recurrent_state"].clone()

    ref_out, ref_state = _run_cfg(
        GdpDecodeConfig(block_v=16, rows_per_thread=1, use_pdl=True)
    )

    cache_dir = tmp_path / f"w8h4_rpt{rows_per_thread}"
    cache_dir.mkdir()
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(cache_dir))
    b12x_comp.clear_compile_cache()
    ck.clear_caches()
    try:
        cand_out, cand_state = _run_cfg(
            GdpDecodeConfig(block_v=64, rows_per_thread=rows_per_thread, use_pdl=True)
        )
        assert torch.equal(cand_out, ref_out)
        assert torch.equal(cand_state, ref_state)

        cuobjdump = _find_cuobjdump()
        if cuobjdump is not None:
            objs = sorted(cache_dir.rglob("*.o"))
            assert len(objs) == 3
            for obj in objs:
                for idx, cubin in enumerate(_extract_em_cuda_cubins(obj)):
                    cp = tmp_path / f"{obj.stem}_{idx}.cubin"
                    cp.write_bytes(cubin)
                    res = subprocess.check_output(
                        [cuobjdump, "--dump-resource-usage", str(cp)], text=True
                    )
                    assert "STACK:0" in res, (
                        f"Register spill on (64, {rows_per_thread}) W=8 H=4:\n{res}"
                    )
    finally:
        ck.clear_caches()
        b12x_comp.clear_compile_cache()


@torch.no_grad()
def test_gpu_unaligned_k_cache_commit_and_multi_layer_commit_fallback() -> None:
    """SF-3: exercise scalar fallback in _stage_k_cache_to_smem with odd k_cache strides."""
    device = require_b12x()
    heads, num_householder, batch, width, layers = 4, 3, 2, 4, 2
    tokens, slots = batch * width, batch + 2
    gen = torch.Generator(device=device).manual_seed(9191)

    caps = gdp_decode.Caps(
        device=device,
        max_tokens=tokens,
        max_seqs=batch,
        max_state_slots=slots,
        heads=heads,
        num_householder=num_householder,
        max_width=width,
        recover_speculative_state=True,
        null_state_index=-1,
    )
    state_init = (
        torch.randn((slots, heads, 64, 128), device=device, generator=gen) * 0.1
    )
    delta_aligned = (
        torch.randn(
            (layers, batch, heads, width, num_householder, 64),
            device=device,
            generator=gen,
        )
        * 0.2
    )
    k_aligned = (
        torch.randn(
            (layers, batch, heads, width, num_householder, 128),
            device=device,
            generator=gen,
        )
        * 0.2
    )
    decay_aligned = (
        torch.rand((layers, batch, heads, width), device=device, generator=gen) * 0.5
        + 0.4
    )

    # Construct a 1-float-shifted (4-byte aligned, NOT 16-byte aligned) k_cache view with
    # odd outer strides so k_cache_aligned is guaranteed False in both commit kernels.
    inner_elems = heads * width * num_householder * 128
    odd_row_stride = inner_elems + 1
    odd_layer_stride = batch * odd_row_stride + 1
    raw_backing = torch.zeros(
        (1 + layers * odd_layer_stride,), dtype=torch.float32, device=device
    )
    k_unaligned = torch.as_strided(
        raw_backing[1:],
        size=(layers, batch, heads, width, num_householder, 128),
        stride=(
            odd_layer_stride,
            odd_row_stride,
            width * num_householder * 128,
            num_householder * 128,
            128,
            1,
        ),
    )
    k_unaligned.copy_(k_aligned)
    assert (k_unaligned.data_ptr() & 15) != 0
    assert (k_unaligned.stride(0) & 3) != 0
    assert (k_unaligned.stride(1) & 3) != 0

    src_idx = torch.tensor([0, 1], dtype=torch.int32, device=device)
    acc_len = torch.tensor([4, 2], dtype=torch.int32, device=device)
    num_seqs = torch.tensor([batch], dtype=torch.int32, device=device)

    decl = gdp_decode.plan(
        caps,
        override=GdpDecodeConfig(block_v=64, rows_per_thread=2, use_pdl=True),
    )
    scratch = torch.empty((1,), dtype=torch.uint8, device=device)
    with PreparationSession(device=device, autotune=False, compile_workers=0) as sess:
        with sess.prepare(
            (
                decl.request(
                    name="unaligned_k",
                    prepare_call=lambda _s: PreparedCall(run=lambda: None),
                ),
            )
        ):
            # Single-layer commit: aligned vs unaligned k_cache must match bitwise.
            st_sl_a = state_init.clone()
            st_sl_u = state_init.clone()
            gdp_decode.run_commit(
                gdp_decode.bind_commit(
                    decl,
                    scratch=scratch,
                    recurrent_state=st_sl_a,
                    delta_cache=delta_aligned[0],
                    k_cache=k_aligned[0],
                    decay_cache=decay_aligned[0],
                    source_state_indices=src_idx,
                    accepted_lens=acc_len,
                    num_seqs=num_seqs,
                )
            )
            gdp_decode.run_commit(
                gdp_decode.bind_commit(
                    decl,
                    scratch=scratch,
                    recurrent_state=st_sl_u,
                    delta_cache=delta_aligned[0],
                    k_cache=k_unaligned[0],
                    decay_cache=decay_aligned[0],
                    source_state_indices=src_idx,
                    accepted_lens=acc_len,
                    num_seqs=num_seqs,
                )
            )
            torch.cuda.synchronize(device)
            assert torch.equal(st_sl_a, st_sl_u)

            # Multi-layer commit: aligned vs unaligned k_cache must match bitwise.
            ml_a = [state_init.clone() for _ in range(layers)]
            ml_u = [state_init.clone() for _ in range(layers)]
            for states, k_buf in ((ml_a, k_aligned), (ml_u, k_unaligned)):
                gdp_decode.run_multi_layer_commit(
                    gdp_decode.bind_multi_layer_commit(
                        decl,
                        scratch=scratch,
                        state_base_addrs=torch.tensor(
                            [s.data_ptr() for s in states],
                            dtype=torch.int64,
                            device=device,
                        ),
                        state_slot_strides=torch.tensor(
                            [s.stride(0) for s in states],
                            dtype=torch.int64,
                            device=device,
                        ),
                        delta_cache=delta_aligned,
                        k_cache=k_buf,
                        decay_cache=decay_aligned,
                        source_state_indices=src_idx,
                        accepted_lens=acc_len,
                        num_seqs=num_seqs,
                    )
                )
            torch.cuda.synchronize(device)
            for l_idx in range(layers):
                assert torch.equal(ml_a[l_idx], ml_u[l_idx])
