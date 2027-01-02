"""Split-K mask-axis ihc_mix: torch reference, single-program parity, offline compile."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from b12x.norm.mhc import _ihc


def _reference(x, fn, scale, base, *, rms_eps, hc_eps, magnitude=2.0, has_post=True):
    flat = x.flatten(1).float()
    mixes = flat @ fn.t() * torch.rsqrt(flat.square().mean(-1, keepdim=True) + rms_eps)
    pre = torch.sigmoid(mixes[:, :4] * scale[0] + base[:4]) + hc_eps
    if not has_post:
        return pre
    post = magnitude * torch.sigmoid(mixes[:, 4:] * scale[1] + base[4:]) + hc_eps
    return torch.cat((pre, post), 1)


def _single_program(
    x, fn, scale, base, *, rms_eps, hc_eps, magnitude=2.0, has_post=True
):
    tokens, _, hidden = x.shape
    mixes = 8 if has_post else 4
    out = torch.empty((tokens, mixes), dtype=torch.float32, device=x.device)
    width = 4 * hidden
    bk = min(1024, 1 << (width - 1).bit_length())
    block = 1 << (mixes - 1).bit_length()
    if tokens:
        _ihc._ihc_mix_kernel[(tokens,)](
            x,
            fn,
            scale,
            base,
            out,
            H=hidden,
            MIXES=mixes,
            MIX_BLOCK=block,
            HAS_POST=has_post,
            RMS_EPS=float(rms_eps),
            HC_EPS=float(hc_eps),
            MAGNITUDE=float(magnitude),
            BK=bk,
            num_warps=4,
        )
    return out


@pytest.mark.skipif(
    os.environ.get("TRITON_INTERPRET") != "1",
    reason="run through the Triton CPU interpreter",
)
def test_ihc_splitk_parity_cpu_interpreter():
    gen = torch.Generator().manual_seed(11)
    for hidden in (3072, 512):
        tokens_list = (1, 2, 64) if hidden == 512 else (1, 2)
        for tokens in tokens_list:
            x = (torch.randn(tokens, 4, hidden, generator=gen) / 3).to(torch.bfloat16)
            for has_post in (True, False):
                mixes = 8 if has_post else 4
                fn = (torch.randn(mixes, 4 * hidden, generator=gen) / 64).float()
                scale = torch.tensor(
                    [0.01, -0.02] if has_post else [0.01], dtype=torch.float32
                )
                base = (torch.randn(mixes, generator=gen) / 5).float()
                kw = dict(rms_eps=1e-5, hc_eps=1e-6, magnitude=2.0, has_post=has_post)
                got = _ihc.ihc_mix(x, fn, scale, base, **kw)
                ref = _reference(x, fn, scale, base, **kw)
                old = _single_program(x, fn, scale, base, **kw)
                assert got.shape == ref.shape == (tokens, mixes)
                assert (got - ref).abs().max().item() <= 1e-6
                assert (got - old).abs().max().item() <= 1e-6


def test_ihc_splitk_interpreter_subprocess():
    if os.environ.get("TRITON_INTERPRET") == "1":
        gen = torch.Generator().manual_seed(11)
        for hidden in (3072, 512):
            tokens_list = (1, 2, 64) if hidden == 512 else (1, 2)
            for tokens in tokens_list:
                x = (torch.randn(tokens, 4, hidden, generator=gen) / 3).to(
                    torch.bfloat16
                )
                for has_post in (True, False):
                    mixes = 8 if has_post else 4
                    fn = (torch.randn(mixes, 4 * hidden, generator=gen) / 64).float()
                    scale = torch.tensor(
                        [0.01, -0.02] if has_post else [0.01], dtype=torch.float32
                    )
                    base = (torch.randn(mixes, generator=gen) / 5).float()
                    kw = dict(
                        rms_eps=1e-5, hc_eps=1e-6, magnitude=2.0, has_post=has_post
                    )
                    got = _ihc.ihc_mix(x, fn, scale, base, **kw)
                    ref = _reference(x, fn, scale, base, **kw)
                    old = _single_program(x, fn, scale, base, **kw)
                    assert (got - ref).abs().max().item() <= 1e-6
                    assert (got - old).abs().max().item() <= 1e-6
        return
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="")
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--splitk-case"],
        env=env,
        text=True,
        capture_output=True,
        timeout=600,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "CASE_OK" in result.stdout


@pytest.mark.skipif(
    os.environ.get("TRITON_INTERPRET") == "1",
    reason="offline PTX compilation is unavailable under TRITON_INTERPRET=1",
)
def test_ihc_splitk_compile_offline():
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from triton import compile as triton_compile

    target = GPUTarget("cuda", 120, 32)

    def _compile(src, num_warps):
        compiled = triton_compile(src, target=target, options={"num_warps": num_warps})
        ptx = compiled.asm.get("ptx", "")
        assert ptx, "expected PTX"
        assert ".local" not in ptx, "expected no local-memory spill in iHC kernels"
        return compiled

    _compile(
        ASTSource(
            fn=_ihc._ihc_mix_splitk_kernel,
            signature={"X": "*bf16", "FN": "*fp32", "PART": "*fp32", "SQ": "*fp32"},
            constexprs=dict(H=3072, MIXES=8, PART_COLS=8, SPLITS=8, BK=1024),
        ),
        num_warps=4,
    )
    for has_post, mixes in ((True, 8), (False, 4)):
        _compile(
            ASTSource(
                fn=_ihc._ihc_mix_kernel,
                signature={
                    "X": "*bf16",
                    "FN": "*fp32",
                    "SCALE": "*fp32",
                    "BASE": "*fp32",
                    "OUT": "*fp32",
                },
                constexprs=dict(
                    H=3072,
                    MIXES=mixes,
                    MIX_BLOCK=8,
                    HAS_POST=has_post,
                    RMS_EPS=1e-5,
                    HC_EPS=1e-6,
                    MAGNITUDE=2.0,
                    BK=1024,
                ),
            ),
            num_warps=4,
        )
    _compile(
        ASTSource(
            fn=_ihc._ihc_mix_merge_kernel,
            signature={
                "PART": "*fp32",
                "SQ": "*fp32",
                "SCALE": "*fp32",
                "BASE": "*fp32",
                "OUT": "*fp32",
            },
            constexprs=dict(
                H=3072,
                MIXES=8,
                PART_COLS=8,
                SPLITS=8,
                HAS_POST=True,
                RMS_EPS=1e-5,
                HC_EPS=1e-6,
                MAGNITUDE=2.0,
            ),
        ),
        num_warps=1,
    )


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "--splitk-case":
    test_ihc_splitk_interpreter_subprocess()
    print("CASE_OK", flush=True)
