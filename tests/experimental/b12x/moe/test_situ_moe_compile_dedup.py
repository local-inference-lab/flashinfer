"""Compile-key, CompileJob, and CUDA cubin deduplication tests for SiTU MoE decode."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from b12x.moe import situ_moe
from b12x.moe.situ_moe import Caps
from b12x.moe.situ_moe._preparation import (
    _COMPILE_VERSION,
    _canonical_decode_max_tokens,
    _compile_key,
    _compile_query_payload,
    _decode_small_pack_routes,
    compile_situ_moe,
)
from b12x.moe.situ_moe._tuning import (
    DECODE_MAX_TOKENS,
    SituMoeConfig,
    SituMoeQuery,
    decode_mxfp8_smem_layout,
    decode_nvfp4_smem_layout,
)
from b12x.preparation import DeviceIdentity, PreparationSession, PreparedCall

SM121_48 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
_HAS_SM120 = torch.cuda.is_available() and situ_moe.is_supported()
_requires_sm120 = pytest.mark.skipif(
    not _HAS_SM120,
    reason="b12x.moe.situ_moe requires SM120/SM121 CUDA device with CUTLASS DSL",
)


@pytest.mark.parametrize("weight_format", ("nvfp4", "mxfp8"))
def test_decode_canonical_max_tokens_preserves_chunk_and_multi_chunk(
    weight_format: str,
) -> None:
    cfg = SituMoeConfig(use_decode_kernel=True, prefill_tile_m=0, fused_route_sum=False)
    keys = {}
    payloads = {}
    for m in (1, 2, 3, 4, 5, 6, 8, 12, 16):
        q = SituMoeQuery(
            weight_format=weight_format,
            hidden=2048,
            intermediate=1024,
            num_experts=64,
            top_k=4,
            max_tokens=m,
            has_csf=False,
            sm_count=48,
        )
        keys[m] = _compile_key(q, cfg, use_pdl=True)
        payloads[m] = _compile_query_payload(q, cfg)

    # 1..4 stay distinct (different token_chunk); 5..16 all collapse to canonical 5.
    assert len({keys[m] for m in (1, 2, 3, 4)}) == 4
    assert len({keys[m] for m in (5, 6, 8, 12, 16)}) == 1
    assert keys[4] != keys[5]
    assert len({payloads[m] for m in (5, 6, 8, 12, 16)}) == 1
    assert payloads[16]["max_tokens"] == 5

    # Small route pack shares DECODE_MAX_TOKENS * top_k across all decode buckets.
    assert (
        _decode_small_pack_routes(
            SituMoeQuery(
                weight_format=weight_format,
                hidden=2048,
                intermediate=1024,
                num_experts=64,
                top_k=4,
                max_tokens=1,
                sm_count=48,
            )
        )
        == DECODE_MAX_TOKENS * 4
    )


def test_decode_canonical_max_tokens_respects_smem_clamped_chunk() -> None:
    # hidden=16384 NVFP4 clamps FC1 token_chunk below 4 due to 99 KiB SMEM limit,
    # while intermediate=1024 stays at chunk=4.
    chunk_fc1 = decode_nvfp4_smem_layout(16384, 16)[2]
    chunk_fc2 = decode_nvfp4_smem_layout(1024, 16)[2]
    assert chunk_fc1 < 4
    assert chunk_fc2 == 4
    for m in (1, 2, 3, 4, 5, 8, 16):
        c1 = _canonical_decode_max_tokens("nvfp4", 16384, m)
        c2 = _canonical_decode_max_tokens("nvfp4", 1024, m)
        assert decode_nvfp4_smem_layout(16384, c1) == decode_nvfp4_smem_layout(16384, m)
        assert (c1 > chunk_fc1) == (m > chunk_fc1)
        assert decode_nvfp4_smem_layout(1024, c2) == decode_nvfp4_smem_layout(1024, m)
        assert (c2 > chunk_fc2) == (m > chunk_fc2)

    # MXFP8 layout equivalence too.
    chunk_mxfp8 = decode_mxfp8_smem_layout(2048, 16)[1]
    assert chunk_mxfp8 == 4
    for m in (1, 2, 4, 5, 8, 16):
        cm = _canonical_decode_max_tokens("mxfp8", 2048, m)
        assert decode_mxfp8_smem_layout(2048, cm) == decode_mxfp8_smem_layout(2048, m)
        assert (cm > chunk_mxfp8) == (m > chunk_mxfp8)


def test_situ_moe_compile_jobs_deduplicate_across_decode_multi_chunk_buckets(
    monkeypatch,
) -> None:
    import b12x._lib.utils.device as dev_utils
    import b12x._lib.utils.pdl as pdl_utils

    monkeypatch.setattr(dev_utils, "get_active_sm_count", lambda _d=None: 48)
    monkeypatch.setattr(pdl_utils, "get_sm_version", lambda _d=None: 121)

    cfg = SituMoeConfig(use_decode_kernel=True, prefill_tile_m=0, fused_route_sum=False)
    detected = SimpleNamespace(ordinal=0, identity=SM121_48)

    jobs_by_m = {}
    plans_by_m = {}
    for m in (1, 2, 4, 5, 6, 8, 12, 16):
        caps = Caps(
            device="cuda:0",
            weight_format="nvfp4",
            hidden=2048,
            intermediate=1024,
            num_experts=64,
            top_k=4,
            max_tokens=m,
            has_csf=False,
        )
        plan = situ_moe.plan(caps)
        plans_by_m[m] = plan
        jobs_by_m[m] = plan._compile_jobs(cfg, detected)

    # All multi-chunk decode buckets {5, 6, 8, 12, 16} produce 1 identical CompileJob.
    assert len({jobs_by_m[m] for m in (5, 6, 8, 12, 16)}) == 1
    assert len({jobs_by_m[m] for m in (1, 2, 4, 5)}) == 4

    # Live scratch sizing and query.max_tokens remain distinct per bucket.
    mem_5 = plans_by_m[5]._memory_requirements(cfg, detected).scratch[0].nbytes
    mem_16 = plans_by_m[16]._memory_requirements(cfg, detected).scratch[0].nbytes
    assert plans_by_m[5].query.max_tokens == 5
    assert plans_by_m[16].query.max_tokens == 16
    assert mem_16 > mem_5


def test_situ_moe_compile_spec_keys_deduplicate_aux_and_fc_kernels_cpu(
    monkeypatch,
) -> None:
    pytest.importorskip("cutlass")
    import b12x.moe.situ_moe._preparation as prep

    specs: list[tuple[str, str]] = []

    def fake_compile(kernel, *args, compile_spec=None, **kwargs):
        del kernel, args, kwargs
        assert compile_spec is not None
        assert compile_spec.version == _COMPILE_VERSION
        specs.append((compile_spec.kernel_id, compile_spec.json_key))
        return SimpleNamespace(__b12x_programs__=())

    monkeypatch.setattr(prep, "b12x_compile", fake_compile)
    monkeypatch.setattr(torch.cuda, "device", lambda _ord: _NullCtx())
    import b12x._lib.utils.device as dev_utils

    monkeypatch.setattr(dev_utils, "current_cuda_stream", lambda: 0)

    from b12x._lib.program_cache import PreparationProgramCache

    cfg = SituMoeConfig(use_decode_kernel=True, prefill_tile_m=0, fused_route_sum=False)
    compile_situ_moe.cache_clear()
    try:
        with PreparationProgramCache().activate():
            for m in (1, 2, 4, 5, 8, 12, 16):
                q = SituMoeQuery(
                    weight_format="nvfp4",
                    hidden=2048,
                    intermediate=1024,
                    num_experts=64,
                    top_k=4,
                    max_tokens=m,
                    has_csf=False,
                    sm_count=48,
                )
                compile_situ_moe(
                    _compile_query_payload(q, cfg),
                    prep.FrozenMapping(cfg.to_dict()),
                    0,
                    True,
                )

        by_id: dict[str, set[str]] = {}
        for kid, jkey in specs:
            by_id.setdefault(kid, set()).add(jkey)
        # 7 buckets -> 1 unique key for quant_fc1, quant_fc2, route_sum, small_pack;
        # 4 unique keys (1, 2, 4, 5) for decode_fc1 and decode_fc2 (5, 8, 12, 16 share 1!).
        assert len(by_id["moe.situ_moe.quant_nvfp4_fc1"]) == 1
        assert len(by_id["moe.situ_moe.quant_nvfp4_fc2"]) == 1
        assert len(by_id["moe.situ_moe.route_sum"]) == 1
        assert len(by_id["moe.situ_moe.small_pack"]) == 1
        assert len(by_id["moe.situ_moe.decode_fc1_nvfp4"]) == 4
        assert len(by_id["moe.situ_moe.decode_fc2_nvfp4"]) == 4
        # Program cache collapsed {5, 8, 12, 16} so b12x_compile was only called for 4 buckets (4 * 6 = 24).
        assert len(specs) == 24
    finally:
        compile_situ_moe.cache_clear()


class _NullCtx:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def _count_o_files(root: Path) -> int:
    return sum(1 for _ in root.rglob("*.o"))


@_requires_sm120
@pytest.mark.parametrize("weight_format", ("nvfp4", "mxfp8"))
def test_situ_moe_decode_shared_cubins_multi_bucket_cuda_graph_parity(
    tmp_path, monkeypatch, weight_format: str
) -> None:
    from b12x._lib.compiler import clear_compile_cache
    from b12x.moe.situ_moe import prepare_mxfp8_scale

    cache_dir = tmp_path / f"compile_cache_{weight_format}"
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(cache_dir))
    clear_compile_cache()
    compile_situ_moe.cache_clear()

    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(123)
    hidden, inter, num_experts, top_k = 512, 256, 16, 4
    cfg = SituMoeConfig(use_decode_kernel=True, prefill_tile_m=0, fused_route_sum=False)

    if weight_format == "nvfp4":
        w13 = torch.randint(
            0,
            256,
            (num_experts, 2 * inter, hidden // 2),
            device=device,
            dtype=torch.uint8,
        )
        w2 = torch.randint(
            0, 256, (num_experts, hidden, inter // 2), device=device, dtype=torch.uint8
        )
        s13 = torch.full(
            (num_experts, 2 * inter, hidden // 16),
            0x38,
            device=device,
            dtype=torch.uint8,
        )
        s2 = torch.full(
            (num_experts, hidden, inter // 16), 0x38, device=device, dtype=torch.uint8
        )
        g13 = torch.ones((2 * num_experts,), device=device, dtype=torch.float32)
        g2 = torch.ones((2 * num_experts,), device=device, dtype=torch.float32)
    else:
        w13 = (torch.randn((num_experts, 2 * inter, hidden), device=device) * 0.25).to(
            torch.float8_e4m3fn
        )
        w2 = (torch.randn((num_experts, hidden, inter), device=device) * 0.25).to(
            torch.float8_e4m3fn
        )
        s13_raw = torch.full(
            (num_experts, 2 * inter, hidden // 32),
            127,
            device=device,
            dtype=torch.uint8,
        )
        s2_raw = torch.full(
            (num_experts, hidden, inter // 32), 127, device=device, dtype=torch.uint8
        )
        s13 = prepare_mxfp8_scale(
            s13_raw, num_experts=num_experts, rows=2 * inter, k=hidden
        )
        s2 = prepare_mxfp8_scale(s2_raw, num_experts=num_experts, rows=hidden, k=inter)
        g13 = None
        g2 = None

    buckets = (5, 8, 12, 16)
    requests = []
    inputs = {}
    try:
        with PreparationSession(
            device=device, autotune=False, compile_workers=0
        ) as session:
            for m in buckets:
                caps = Caps(
                    device=device,
                    weight_format=weight_format,
                    hidden=hidden,
                    intermediate=inter,
                    num_experts=num_experts,
                    top_k=top_k,
                    max_tokens=m,
                    has_csf=False,
                )
                plan = situ_moe.plan(caps, override=cfg)
                x = torch.randn((m, hidden), device=device, dtype=torch.bfloat16) * 0.5
                ids = (
                    torch.arange(m * top_k, device=device, dtype=torch.int32)
                    .remainder(num_experts)
                    .view(m, top_k)
                    .contiguous()
                )
                weights = torch.full(
                    (m, top_k), 1.0 / top_k, device=device, dtype=torch.float32
                )
                out = torch.full_like(x, float("nan"))
                (spec,) = plan.scratch_specs()
                scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
                inputs[m] = (plan, x, ids, weights, out, scratch)
                requests.append(
                    plan.request(
                        name=f"situ_{weight_format}_m{m}",
                        prepare_call=lambda state,
                        p=plan,
                        x=x,
                        ids=ids,
                        w=weights,
                        o=out,
                        s=scratch: PreparedCall(
                            run=lambda: state.run(
                                state.bind(
                                    plan=p,
                                    x=x,
                                    ids=ids,
                                    weights=w,
                                    w13=w13,
                                    s13=s13,
                                    w2=w2,
                                    s2=s2,
                                    output=o,
                                    scratch=s,
                                    g13=g13,
                                    g2=g2,
                                )
                            )
                        ),
                    )
                )
            session.prepare(tuple(requests))

            # All 4 multi-chunk buckets {5, 8, 12, 16} compile only ONE set of 6 kernels!
            assert _count_o_files(cache_dir) == 6

            # Run M=16 via CUDAGraph replay and verify every token row matches M=5..16
            # (including routes beyond 5*top_k so small_pack cannot truncate!).
            plan16, x16, ids16, w16, out16, scr16 = inputs[16]
            b16 = situ_moe.bind(
                plan16,
                x=x16,
                ids=ids16,
                weights=w16,
                w13=w13,
                s13=s13,
                w2=w2,
                s2=s2,
                output=out16,
                scratch=scr16,
                g13=g13,
                g2=g2,
            )
            situ_moe.run(b16)
            torch.cuda.synchronize()
            ref16 = out16.clone()

            out16.fill_(float("nan"))
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                situ_moe.run(b16)
            out16.fill_(float("nan"))
            g.replay()
            torch.cuda.synchronize()
            assert torch.isfinite(out16).all()
            assert torch.equal(out16, ref16)
            # Verify tail rows (tokens 5..15, routes >= 5*top_k) are non-zero (no small_pack truncation!)
            assert out16[5:].abs().max().item() > 0.0
            g.reset()

            # Verify M=16 prefix matches M=8 when fed identical first 8 tokens/routes.
            plan8, _, _, _, out8, scr8 = inputs[8]
            out8.fill_(float("nan"))
            b8 = situ_moe.bind(
                plan8,
                x=x16[:8].contiguous(),
                ids=ids16[:8].contiguous(),
                weights=w16[:8].contiguous(),
                w13=w13,
                s13=s13,
                w2=w2,
                s2=s2,
                output=out8,
                scratch=scr8,
                g13=g13,
                g2=g2,
            )
            situ_moe.run(b8)
            torch.cuda.synchronize()
            torch.testing.assert_close(out8, out16[:8], rtol=1e-2, atol=1e-2)
    finally:
        clear_compile_cache()
        compile_situ_moe.cache_clear()
