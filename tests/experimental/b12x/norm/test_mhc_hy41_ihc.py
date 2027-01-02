"""Hy4.1 pre-only iHC: hidden 3072 planning and Triton reference parity on CPU."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from b12x.norm import mhc
from b12x.norm.mhc import _ihc, _impl, _kernels
from b12x.norm.mhc._tuning import MhcQuery, TUNING
from b12x.preparation import DeviceIdentity, FrozenMapping

SM120 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000")


def _query(
    *, tokens: int, operation: str = "pre", lagged: bool = True, norm: bool = False
) -> MhcQuery:
    hidden = 3072
    return MhcQuery(
        dtype="bfloat16",
        max_tokens=tokens,
        hidden_size=hidden,
        split_k=hidden * 4 // 256,
        operation=operation,
        expanded_residual=(operation == "pre"),
        lagged_mix=lagged,
        has_norm_weight=norm,
        rms_eps=1e-5,
        norm_eps=1e-5 if norm else 0.0,
        sinkhorn_iters=20,
        smem_limit=99 << 10,
        controls=FrozenMapping({"B12X_AUTOTUNE_EFFORT": "off"}),
    )


def test_mhc_accepts_hidden_3072_geometry():
    assert 3072 in _impl.MHC_SUPPORTED_HIDDEN_SIZES
    assert 3072 in _impl._COLLAPSE_SUPPORTED_HIDDEN_SIZES
    assert _impl._supports_mhc_post_hidden(3072)
    assert 3072 in _kernels._SUPPORTED_HIDDEN_SIZES
    assert _kernels._source_tiles_for_hidden(3072) == 24
    assert _kernels._split_k_for_hidden(3072) == 48
    assert _kernels._hidden_specialization_name(3072) == "hidden3072"


@pytest.mark.parametrize(
    "operation,lagged,norm",
    [("pre", True, False), ("post_pre", True, True), ("pre", False, False)],
)
@pytest.mark.parametrize("tokens", [1, 16, 256, 1024])
def test_mhc_planning_for_hidden_3072(operation, lagged, norm, tokens):
    query = _query(tokens=tokens, operation=operation, lagged=lagged, norm=norm)
    config = TUNING.default_config(query, SM120)
    TUNING.validate_config(query, config, SM120)
    assert config.backend in ("native", "tf32_fused", "tf32_tma", "tf32_gram_proj")


def test_mhc_plan_accepts_hidden_3072_caps():
    caps = mhc.Caps(device="cpu", max_tokens=16, hidden_size=3072)
    plan = mhc.plan(
        caps,
        invocation=FrozenMapping(
            {
                "operation": "pre",
                "output_mode": "provided",
                "expanded_residual": True,
                "lagged_mix": True,
                "rms_eps": 1e-5,
                "hc_eps": 1e-6,
                "sinkhorn_iters": 20,
            }
        ),
    )
    assert plan.query.hidden_size == 3072 and plan.query.split_k == 48


def _ihc_case():
    gen = torch.Generator().manual_seed(7)
    hidden = 3072
    for tokens in (0, 1, 4):
        x = (torch.randn(tokens, 4, hidden, generator=gen) / 3).to(torch.bfloat16)
        fn = (torch.randn(8, 4 * hidden, generator=gen) / 64).float()
        scale = torch.tensor([0.01, -0.02], dtype=torch.float32)
        base = (torch.randn(8, generator=gen) / 5).float()
        gates = _ihc.ihc_mix(x, fn, scale, base, rms_eps=1e-5, hc_eps=1e-6)
        flat = x.flatten(1).float()
        mixes = flat @ fn.t() * torch.rsqrt(flat.square().mean(-1, keepdim=True) + 1e-5)
        pre = torch.sigmoid(mixes[:, :4] * scale[0] + base[:4]) + 1e-6
        post = 2.0 * torch.sigmoid(mixes[:, 4:] * scale[1] + base[4:]) + 1e-6
        expected = torch.cat((pre, post), 1)
        if tokens == 0:
            assert gates.shape == (0, 8)
            continue
        torch.testing.assert_close(gates, expected, rtol=0, atol=1e-6)
        y = _ihc.ihc_apply(x, gates)
        y_ref = (gates[:, :4, None] * x.float()).sum(1).to(torch.bfloat16)
        torch.testing.assert_close(y, y_ref, rtol=0, atol=1.0 / 64)
    # Regression: ihc_apply must honour the gate row stride. Head gates are
    # [T, 4] (stride 4), not [T, 8]; reading PRE + token*8 garbles rows >= 1.
    for tokens in (2, 4):
        x4 = (torch.randn(tokens, 4, hidden, generator=gen) / 3).to(torch.bfloat16)
        g4 = torch.rand(tokens, 4, generator=gen).float()
        y4 = _ihc.ihc_apply(x4, g4)
        y4_ref = (g4[:, :4, None] * x4.float()).sum(1).to(torch.bfloat16)
        torch.testing.assert_close(y4, y4_ref, rtol=0, atol=1.0 / 64)
    # hc_head: four-column collapse with magnitude-free sigmoid and eps.
    x = (torch.randn(2, 4, hidden, generator=gen) / 3).to(torch.bfloat16)
    hfn = (torch.randn(4, 4 * hidden, generator=gen) / 64).float()
    hscale = torch.tensor([0.01], dtype=torch.float32)
    hbase = (torch.randn(4, generator=gen) / 5).float()
    hg = _ihc.ihc_head_collapse(x, hfn, hscale, hbase, hc_eps=1e-6)
    flat = x.flatten(1).float()
    hm = flat @ hfn.t() * torch.rsqrt(flat.square().mean(-1, keepdim=True) + 1e-5)
    torch.testing.assert_close(
        hg, torch.sigmoid(hm * hscale[0] + hbase) + 1e-6, rtol=0, atol=1e-6
    )


def test_mhc_hidden3072_specialization_compiles_offline_sm120(monkeypatch, tmp_path):
    """The newly admitted production hidden3072 mHC route compiles on sm_120a (CPU-only)."""
    pytest.importorskip("cutlass")
    cuda_drv = pytest.importorskip("cuda.bindings.driver")
    from types import SimpleNamespace

    from cutlass.cutlass_dsl import CuTeDSL
    from b12x._lib import compiler as b12x_compiler
    from b12x._lib.compile_options import clear_options_cache
    from b12x.norm.mhc import _fused_tf32, _preparation
    from b12x.preparation import DeviceIdentity, FrozenMapping

    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(CuTeDSL._get_dsl().envar, "arch", "sm_120a")
    monkeypatch.setattr(b12x_compiler, "_OFFLINE_CUTE_NO_JIT", True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr("b12x._lib.utils.pdl.get_sm_version", lambda _dev: 120)
    monkeypatch.setattr(
        _fused_tf32, "current_cuda_stream", lambda: cuda_drv.CUstream(0)
    )
    monkeypatch.setattr(_kernels, "current_cuda_stream", lambda: cuda_drv.CUstream(0))
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev: SimpleNamespace(
            shared_memory_per_block_optin=101_376, multi_processor_count=188
        ),
    )
    b12x_compiler.clear_compile_cache()
    clear_options_cache()
    _preparation._compile_mhc.cache_clear()
    try:
        caps = mhc.Caps(device="cpu", max_tokens=16, hidden_size=3072)
        plan = mhc.plan(
            caps,
            invocation=FrozenMapping(
                {
                    "operation": "pre",
                    "output_mode": "provided",
                    "expanded_residual": True,
                    "lagged_mix": False,
                    "rms_eps": 1e-5,
                    "hc_eps": 1e-6,
                    "sinkhorn_iters": 20,
                }
            ),
        )
        query = plan.query
        config = TUNING.default_config(query, SM120)
        native = _preparation._lower_native(
            query, config, SimpleNamespace(identity=SM120)
        )
        programs = _preparation.compile_mhc(
            TUNING.encode_query(query),
            config.to_dict(),
            _preparation._native_payload(native),
            0,
        )
        names = {
            program.name
            for carrier in programs.values()
            for program in getattr(carrier, "__b12x_programs__", ())
        }
        assert any("hidden3072" in name for name in names), names
    finally:
        _preparation._compile_mhc.cache_clear()
        b12x_compiler.clear_compile_cache()
        clear_options_cache()


def test_ihc_triton_parity_cpu_interpreter():
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="")
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--case"],
        env=env,
        text=True,
        capture_output=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "CASE_OK" in result.stdout


def test_ihc_apply_rejects_aliased_out():
    """An ``out`` that aliases ``x`` or ``gates`` would race across CTAs."""
    import torch

    from b12x.norm.mhc import _ihc

    x = torch.randn(2, 4, 64, dtype=torch.bfloat16)
    gates = torch.rand(2, 8, dtype=torch.float32)
    # out aliasing x: a view into the same storage.
    aliased = x.reshape(-1)[: 2 * 64].view(2, 64)
    try:
        _ihc.ihc_apply(x, gates, out=aliased)
    except ValueError as exc:
        assert "alias" in str(exc)
    else:
        raise AssertionError("expected ValueError for an out aliasing x")


def test_ihc_mix_rejects_cross_device_operands():
    """fn/scale/base must live on x's device (checked before allocation).

    Uses a ``meta`` tensor for each operand in turn so the guard runs on CPU-only
    hosts too and every branch (fn, scale, base) is covered, not just fn.
    """
    import torch

    from b12x.norm.mhc import _ihc

    x = torch.randn(2, 4, 64, dtype=torch.bfloat16)
    fn = torch.randn(8, 256, dtype=torch.float32)
    scale = torch.tensor([0.01, -0.02], dtype=torch.float32)
    base = torch.randn(8, dtype=torch.float32)
    for name, replacement in (
        ("fn", fn.to("meta")),
        ("scale", scale.to("meta")),
        ("base", base.to("meta")),
    ):
        kwargs = {"fn": fn, "scale": scale, "base": base, **{name: replacement}}
        try:
            _ihc.ihc_mix(
                x,
                kwargs["fn"],
                kwargs["scale"],
                kwargs["base"],
                rms_eps=1e-5,
                hc_eps=1e-6,
            )
        except ValueError as exc:
            assert "same device" in str(exc), (name, exc)
        else:
            raise AssertionError(f"expected ValueError for off-device {name}")


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "--case":
    _ihc_case()
    print("CASE_OK", flush=True)
