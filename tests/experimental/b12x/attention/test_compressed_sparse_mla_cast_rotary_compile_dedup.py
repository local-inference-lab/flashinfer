"""CPU compile-job dedup and SM12x CUDA single-cubin tests for CSMLA cast and rotary."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from b12x.attention.compressed_sparse_mla import cast, rotary
from b12x.preparation import detect_device


def test_csmla_cast_compile_jobs_deduplicate_across_max_elements() -> None:
    detected = SimpleNamespace(ordinal=0)
    cfg = cast.TUNING.default_config(
        cast.Query(max_elements=1, input_dtype="bfloat16", output_dtype="float32"), None
    )

    bf16_to_fp32_jobs = {
        cast.plan(
            cast.Query(max_elements=n, input_dtype="bfloat16", output_dtype="float32"),
            device="cuda:0",
        )._compile_jobs(cfg, detected)
        for n in (0, 1, 64, 513, 4096, 131072)
    }
    fp32_to_bf16_jobs = {
        cast.plan(
            cast.Query(max_elements=n, input_dtype="float32", output_dtype="bfloat16"),
            device="cuda:0",
        )._compile_jobs(cfg, detected)
        for n in (1, 128, 8192)
    }
    assert len(bf16_to_fp32_jobs) == 1
    assert len(fp32_to_bf16_jobs) == 1
    assert bf16_to_fp32_jobs != fp32_to_bf16_jobs


def test_csmla_rotary_compile_jobs_deduplicate_within_pdl_regimes() -> None:
    detected = SimpleNamespace(ordinal=0)
    cfg = rotary.TUNING.default_config(
        rotary.Query(max_rows=1, heads=16, dim=512, rope_dim=64), None
    )

    # All small-grid buckets (max_rows <= 256) share one CompileJob;
    # all large-grid buckets (max_rows > 256) share one CompileJob.
    small_jobs = {
        rotary.plan(
            rotary.Query(max_rows=rows, heads=16, dim=512, rope_dim=64),
            device="cuda:0",
        )._compile_jobs(cfg, detected)
        for rows in (1, 2, 8, 32, 128, 256)
    }
    large_jobs = {
        rotary.plan(
            rotary.Query(max_rows=rows, heads=16, dim=512, rope_dim=64),
            device="cuda:0",
        )._compile_jobs(cfg, detected)
        for rows in (257, 512, 1024, 4096, 16384)
    }
    inv_small_jobs = {
        rotary.plan(
            rotary.Query(max_rows=rows, heads=16, dim=512, rope_dim=64, inverse=True),
            device="cuda:0",
        )._compile_jobs(cfg, detected)
        for rows in (1, 64, 256)
    }

    assert len(small_jobs) == 1
    assert len(large_jobs) == 1
    assert len(inv_small_jobs) == 1
    assert small_jobs != large_jobs
    assert small_jobs != inv_small_jobs


def test_csmla_cast_materialize_preserves_distinct_max_elements_capacity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    compile_calls: list[tuple[str, str, int]] = []
    fake_raw = SimpleNamespace(__b12x_programs__=())
    fake_prog = cast._CastProgram(raw=fake_raw, types=(cast.BFloat16, cast.Float32))

    def _fake_compile_cast(payload, ordinal):
        q = cast.Query(**dict(payload))
        compile_calls.append((q.input_dtype, q.output_dtype, q.max_elements))
        return fake_prog

    monkeypatch.setattr(cast, "compile_cast", _fake_compile_cast)
    monkeypatch.setattr(cast, "load_programs", lambda obj: None)

    detected = SimpleNamespace(ordinal=0)
    sel = SimpleNamespace(config=None)
    st_small = cast.plan(
        cast.Query(max_elements=16, input_dtype="bfloat16", output_dtype="float32"),
        device="cuda:0",
    )._materialize(sel, detected)
    st_large = cast.plan(
        cast.Query(max_elements=4096, input_dtype="bfloat16", output_dtype="float32"),
        device="cuda:0",
    )._materialize(sel, detected)

    assert compile_calls == [
        ("bfloat16", "float32", 1),
        ("bfloat16", "float32", 1),
    ]
    assert st_small.query.max_elements == 16
    assert st_large.query.max_elements == 4096
    assert st_small.raw is st_large.raw


def _require_sm12x_gpu() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    major, _ = torch.cuda.get_device_capability()
    if major != 12:
        pytest.skip(f"SM12x required; got SM{major}x")
    return torch.device("cuda", torch.cuda.current_device())


def test_csmla_cast_and_rotary_single_cubin_and_capacity_enforcement_cuda(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    dev = _require_sm12x_gpu()
    import b12x._lib.compiler as b12x_comp
    from b12x._lib.program_cache import PreparationProgramCache

    cache_dir = tmp_path / "csmla_cast_rotary_dedup"
    cache_dir.mkdir()
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(cache_dir))
    b12x_comp.clear_compile_cache()

    detected = detect_device(dev)
    sel = SimpleNamespace(config=None)
    try:
        with PreparationProgramCache().activate():
            # Cast: 4 distinct max_elements buckets share 1 compiled raw program and 1 .o.
            cast_states = [
                cast.plan(
                    cast.Query(
                        max_elements=n, input_dtype="bfloat16", output_dtype="float32"
                    ),
                    device=dev,
                )._materialize(sel, detected)
                for n in (16, 257, 1024, 4096)
            ]
            assert len({id(st.raw) for st in cast_states}) == 1
            for st, n in zip(cast_states, (16, 257, 1024, 4096), strict=True):
                src = torch.randn(n, dtype=torch.bfloat16, device=dev)
                out = torch.full((n,), float("nan"), dtype=torch.float32, device=dev)
                st.run(src, out=out)
                torch.cuda.synchronize()
                torch.testing.assert_close(out, src.to(torch.float32), atol=0, rtol=0)
            # Capacity bound is still enforced per bucket.
            too_big = torch.empty(17, dtype=torch.bfloat16, device=dev)
            too_big_out = torch.empty(17, dtype=torch.float32, device=dev)
            with pytest.raises(ValueError, match="prepared capacity"):
                cast_states[0].run(too_big, out=too_big_out)

            # Rotary: small-grid buckets (<=256) share 1 program, large-grid (>256) share 1.
            rot_small = [
                rotary.plan(
                    rotary.Query(max_rows=r, heads=8, dim=128, rope_dim=64),
                    device=dev,
                )._materialize(sel, detected)
                for r in (4, 64, 256)
            ]
            rot_large = [
                rotary.plan(
                    rotary.Query(max_rows=r, heads=8, dim=128, rope_dim=64),
                    device=dev,
                )._materialize(sel, detected)
                for r in (257, 512)
            ]
            assert len({id(st.program) for st in rot_small}) == 1
            assert len({id(st.program) for st in rot_large}) == 1
            assert id(rot_small[0].program) != id(rot_large[0].program)

            # Verify numerical parity between small-grid and large-grid programs on same input.
            torch.manual_seed(7)
            x = torch.randn((16, 8, 128), dtype=torch.bfloat16, device=dev)
            pos = torch.arange(16, dtype=torch.int64, device=dev)
            cs = torch.randn((32, 64), dtype=torch.float32, device=dev)
            out_s = torch.full_like(x, float("nan"))
            out_l = torch.full_like(x, float("nan"))
            rot_small[1].run(x, pos, cs, out=out_s)
            rot_large[0].run(x, pos, cs, out=out_l)
            torch.cuda.synchronize()
            assert torch.isfinite(out_s).all()
            torch.testing.assert_close(out_s, out_l, atol=0, rtol=0)
            # Capacity bound is still enforced per bucket.
            with pytest.raises(ValueError, match="prepared geometry"):
                rot_small[0].run(x, pos, cs, out=out_s)

            # 1 cast .o + 2 rotary .o (small-grid PDL + large-grid non-PDL) = 3 total.
            assert len(list(cache_dir.rglob("*.o"))) == 3
    finally:
        b12x_comp.clear_compile_cache()
