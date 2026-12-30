"""CPU compile-job dedup and SM12x CUDA single-cubin parity tests for dense MLA."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from b12x.attention import dense_mla
from b12x.attention._shared import static_fp8_quant
from b12x.attention.dense_mla import _kernel as dm_kernel
from b12x.attention.dense_mla._reference import dense_mla_reference
from b12x.attention.dense_mla._scratch import Caps
from b12x.attention.dense_mla._tuning import DenseMlaConfig
from b12x.preparation import detect_device


def _caps(
    *,
    mode: str = "decode",
    kv_dtype: torch.dtype = torch.bfloat16,
    q_dtype: torch.dtype | None = None,
    heads: int = 16,
    max_total_q: int = 1,
    max_batch: int = 1,
    max_cache_tokens: int = 2048,
    num_cache_pages: int = 64,
    page_size: int = 64,
    window_size: int | None = None,
    causal: bool = True,
    device: str | torch.device = "cpu",
) -> Caps:
    return Caps(
        device=device,
        mode=mode,
        kv_dtype=kv_dtype,
        q_dtype=kv_dtype if q_dtype is None else q_dtype,
        num_q_heads=heads,
        page_size=page_size,
        max_total_q=max_total_q,
        max_batch=max_batch,
        max_cache_tokens=max_cache_tokens,
        max_page_table_width=(max_cache_tokens + page_size - 1) // page_size,
        num_cache_pages=num_cache_pages,
        window_size=window_size,
        causal=causal,
    )


def _job_keys(plan, config, detected):
    return plan._compile_jobs(config, detected)


def test_compile_jobs_deduplicate_across_batch_q_rows_and_pool_sizes() -> None:
    detected = SimpleNamespace(ordinal=0)

    # 1. Decode buckets (query_tile=1): B=1..64 and varying pool/cache sizes in the
    #    same merge_weight_capacity bucket (<= 256 splits) map to ONE CompileJob.
    split_cfg = DenseMlaConfig(max_splits=8)
    decode_jobs = {
        _job_keys(
            dense_mla.plan(
                _caps(
                    mode="decode",
                    kv_dtype=torch.bfloat16,
                    max_total_q=b,
                    max_batch=b,
                    max_cache_tokens=kv,
                    num_cache_pages=pages,
                )
            ),
            split_cfg,
            detected,
        )
        for b, kv, pages in (
            (1, 1024, 32),
            (4, 2048, 128),
            (16, 4096, 512),
            (64, 16384, 2048),
        )
    }
    assert len(decode_jobs) == 1

    # Also deduplicates with verify/extend when max_batch > 1 (query_tile=1).
    verify_b2_job = _job_keys(
        dense_mla.plan(
            _caps(
                mode="verify",
                kv_dtype=torch.bfloat16,
                max_total_q=8,
                max_batch=2,
                max_cache_tokens=4096,
                num_cache_pages=256,
            )
        ),
        DenseMlaConfig(max_splits=4),
        detected,
    )
    assert verify_b2_job in decode_jobs

    # 2. Single-split mode (split_kv=False) deduplicates across all capacities, even
    #    across cache_tokens that would fall in different merge buckets when split.
    single_jobs = {
        _job_keys(
            dense_mla.plan(
                _caps(
                    mode="decode",
                    kv_dtype=torch.bfloat16,
                    max_total_q=b,
                    max_batch=b,
                    max_cache_tokens=kv,
                    num_cache_pages=pages,
                )
            ),
            DenseMlaConfig(max_splits=1),
            detected,
        )
        for b, kv, pages in ((1, 512, 16), (32, 32768, 1024))
    }
    assert len(single_jobs) == 1
    assert single_jobs != decode_jobs

    # 3. Distinct query_tile (extend B=1 FP8 Q=2 -> tile=2 vs Q=4,16 -> tile=4) stay distinct,
    #    while Q=4 and Q=16 (both tile=4) deduplicate!
    fp8_tile2 = _job_keys(
        dense_mla.plan(
            _caps(
                mode="extend",
                q_dtype=torch.bfloat16,
                kv_dtype=torch.float8_e4m3fn,
                max_total_q=2,
                max_batch=1,
                max_cache_tokens=2048,
            )
        ),
        DenseMlaConfig(max_splits=4),
        detected,
    )
    fp8_tile4_q4 = _job_keys(
        dense_mla.plan(
            _caps(
                mode="extend",
                q_dtype=torch.bfloat16,
                kv_dtype=torch.float8_e4m3fn,
                max_total_q=4,
                max_batch=1,
                max_cache_tokens=2048,
            )
        ),
        DenseMlaConfig(max_splits=4),
        detected,
    )
    fp8_tile4_q16 = _job_keys(
        dense_mla.plan(
            _caps(
                mode="extend",
                q_dtype=torch.bfloat16,
                kv_dtype=torch.float8_e4m3fn,
                max_total_q=16,
                max_batch=1,
                max_cache_tokens=8192,
                num_cache_pages=512,
            )
        ),
        DenseMlaConfig(max_splits=12),
        detected,
    )
    assert fp8_tile4_q4 == fp8_tile4_q16
    assert fp8_tile2 != fp8_tile4_q4

    # 4. Different merge_weight_capacity buckets (256 vs 1024) stay distinct when split_kv=True.
    merge_1024 = _job_keys(
        dense_mla.plan(
            _caps(
                mode="decode",
                kv_dtype=torch.bfloat16,
                max_total_q=1,
                max_batch=1,
                max_cache_tokens=32768,
                num_cache_pages=1024,
            )
        ),
        DenseMlaConfig(max_splits=8),
        detected,
    )
    assert merge_1024 not in decode_jobs


def test_static_fp8_quant_cache_key_invariant_to_max_numel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x._lib.compile_plan import compile_only_launches

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    src1 = torch.empty((1, 16, 576), dtype=torch.bfloat16)
    dst1 = torch.empty((1, 16, 576), dtype=torch.float8_e4m3fn)
    src8 = torch.empty((8, 16, 576), dtype=torch.bfloat16)
    dst8 = torch.empty((8, 16, 576), dtype=torch.float8_e4m3fn)
    scale = torch.ones((1,), dtype=torch.float32)

    b1 = static_fp8_quant.bind(
        source=src1, output=dst1, scale=scale, max_numel=src1.numel()
    )
    b8 = static_fp8_quant.bind(
        source=src8, output=dst8, scale=scale, max_numel=src8.numel()
    )
    with compile_only_launches():
        _, _, spec1 = static_fp8_quant._launch(b1)
        _, _, spec8 = static_fp8_quant._launch(b8)
    assert spec1.json_key == spec8.json_key
    assert spec1.version == 7
    assert static_fp8_quant._cache_key(b1) == static_fp8_quant._cache_key(b8) == (0,)
    assert static_fp8_quant._signature(b1) != static_fp8_quant._signature(b8)


@pytest.mark.parametrize("mode", ("extend", "verify"))
def test_compile_query_mixed_precision_single_row_padded_q_stays_contiguous(
    mode: str,
) -> None:
    """Single-row padded BF16 q in mixed BF16/E4M3 extend/verify (max_batch=1)
    canonicalizes q strides to contiguous when canon_q_rows > 1 and deduplicates
    onto the contiguous compile job while preserving the live ABI on the plan.
    """
    from b12x.attention.dense_mla._preparation import _compile_query

    detected = SimpleNamespace(ordinal=0)
    heads, head_dim, v_dim, page_size = 8, 576, 512, 64
    caps = _caps(
        mode=mode,
        q_dtype=torch.bfloat16,
        kv_dtype=torch.float8_e4m3fn,
        heads=heads,
        max_total_q=1,
        max_batch=1,
        max_cache_tokens=1024,
        num_cache_pages=32,
        page_size=page_size,
        device="cpu",
    )
    q_padded = torch.empty((1, heads + 1, head_dim), dtype=torch.bfloat16)[:, :heads, :]
    q_contig = torch.empty((1, heads, head_dim), dtype=torch.bfloat16)
    kv_cache = torch.empty((32, page_size, head_dim), dtype=torch.float8_e4m3fn)
    output = torch.empty((1, heads, v_dim), dtype=torch.bfloat16)
    page_table = torch.zeros((1, 16), dtype=torch.int32)
    cache_seqlens = torch.ones((1,), dtype=torch.int32)
    cu_seqlens_q = torch.tensor([0, 1], dtype=torch.int32)
    kv_scale = torch.ones((1,), dtype=torch.float32)
    q_scale = torch.ones((1,), dtype=torch.float32)

    inv_padded = dense_mla.invocation_from_tensors(
        caps,
        q=q_padded,
        kv_cache=kv_cache,
        output=output,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
        kv_scale=kv_scale,
        q_scale=q_scale,
    )
    inv_contig = dense_mla.invocation_from_tensors(
        caps,
        q=q_contig,
        kv_cache=kv_cache,
        output=output,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
        kv_scale=kv_scale,
        q_scale=q_scale,
    )

    p_padded = dense_mla.plan(caps, invocation=inv_padded)
    p_contig = dense_mla.plan(caps, invocation=inv_contig)
    cfg = DenseMlaConfig(max_splits=4)

    canon = _compile_query(p_padded.query, cfg)
    assert canon.abi["q"]["shape"] == (2, heads, head_dim)
    assert canon.abi["q"]["strides"] == (heads * head_dim, head_dim, 1)
    assert p_padded.query.abi["q"]["strides"] == ((heads + 1) * head_dim, head_dim, 1)
    assert p_padded._compile_jobs(cfg, detected) == p_contig._compile_jobs(
        cfg, detected
    )


def test_dense_mla_mixed_precision_single_row_padded_q_extend_cuda() -> None:
    """compile_dense_mla and materialize succeed on a single-row padded BF16 q in
    mixed BF16/E4M3 extend (max_batch=1) mode and match FP32 reference.
    """
    dev = _require_sm12x_gpu()
    from b12x._lib.program_cache import PreparationProgramCache

    detected = detect_device(dev)
    heads, head_dim, v_dim, page_size, kv_len = 8, 576, 512, 64, 512
    pages_per_req = kv_len // page_size
    num_pages = pages_per_req + 4
    torch.manual_seed(640)

    q_storage = (
        torch.randn((1, heads + 1, head_dim), dtype=torch.bfloat16, device=dev) * 0.25
    )
    q = q_storage[:, :heads, :]
    assert q.stride() == ((heads + 1) * head_dim, head_dim, 1)

    kv_scale = torch.tensor([0.5], dtype=torch.float32, device=dev)
    q_scale = torch.tensor([0.5], dtype=torch.float32, device=dev)
    kv_bf16 = (
        torch.randn((num_pages, page_size, head_dim), dtype=torch.bfloat16, device=dev)
        * 0.25
    )
    kv_cache = (kv_bf16.float() / kv_scale.item()).to(torch.float8_e4m3fn)
    output = torch.full(
        (1, heads, v_dim), float("nan"), dtype=torch.bfloat16, device=dev
    )
    page_table = torch.arange(pages_per_req, dtype=torch.int32, device=dev).reshape(
        1, pages_per_req
    )
    cache_seqlens = torch.tensor([kv_len], dtype=torch.int32, device=dev)
    cu_seqlens_q = torch.tensor([0, 1], dtype=torch.int32, device=dev)

    caps = _caps(
        mode="extend",
        q_dtype=torch.bfloat16,
        kv_dtype=torch.float8_e4m3fn,
        heads=heads,
        max_total_q=1,
        max_batch=1,
        max_cache_tokens=kv_len,
        num_cache_pages=num_pages,
        page_size=page_size,
        device=dev,
    )
    inv = dense_mla.invocation_from_tensors(
        caps,
        q=q,
        kv_cache=kv_cache,
        output=output,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
        kv_scale=kv_scale,
        q_scale=q_scale,
    )
    p = dense_mla.plan(caps, invocation=inv)
    cfg = DenseMlaConfig(max_splits=4)

    with PreparationProgramCache().activate():
        st = p._materialize(SimpleNamespace(config=cfg), detected)
        (sp,) = st.scratch_specs()
        scratch = torch.empty(sp.shape, dtype=sp.dtype, device=dev)
        binding = st.bind(
            q=q,
            kv_cache=kv_cache,
            output=output,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
            kv_scale=kv_scale,
            q_scale=q_scale,
            scratch=scratch,
        )
        st.prime(binding)
        st.run(binding)
        torch.cuda.synchronize()

    ref_out, _ = dense_mla_reference(
        q,
        kv_cache,
        page_table,
        cache_seqlens,
        cu_seqlens_q,
        kv_scale=kv_scale,
        q_scale=q_scale,
    )
    assert torch.isfinite(output).all()
    cos = float(
        torch.nn.functional.cosine_similarity(
            output.float().flatten(), ref_out.float().flatten(), dim=0
        ).item()
    )
    assert cos >= 0.999, f"cos={cos:.6f}"


def _require_sm12x_gpu() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    major, _ = torch.cuda.get_device_capability()
    if major != 12:
        pytest.skip(f"SM12x required; got SM{major}x")
    return torch.device("cuda", torch.cuda.current_device())


@pytest.mark.parametrize(
    "q_dtype,kv_dtype",
    [
        (torch.bfloat16, torch.bfloat16),
        (torch.bfloat16, torch.float8_e4m3fn),
    ],
)
def test_dense_mla_single_cubin_across_batch_and_q_buckets_cuda(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    q_dtype: torch.dtype,
    kv_dtype: torch.dtype,
) -> None:
    """Multiple decode/verify batch buckets (B=1, B=4, B=16, verify B=2 Q=8) share
    one compiled forward + merge (+ quantizer) cubin set and match FP32 reference,
    including CUDAGraph capture & replay with NaN-poisoned outputs.
    """
    dev = _require_sm12x_gpu()
    import b12x._lib.compiler as b12x_comp
    from b12x._lib.program_cache import PreparationProgramCache

    cache_dir = tmp_path / f"dmla_{kv_dtype}"
    cache_dir.mkdir()
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(cache_dir))
    b12x_comp.clear_compile_cache()
    dm_kernel.clear_dense_mla_kernel_caches()

    detected = detect_device(dev)
    heads, page_size, head_dim, v_dim = 16, 64, 576, 512
    cases = [
        ("decode", 1, 1, 512, 4),
        ("decode", 4, 4, 1024, 6),
        ("decode", 16, 16, 1024, 8),
        ("verify", 8, 2, 1024, 4),
    ]

    forward_cubins = []
    merge_cubins = []
    quant_cubins = []
    try:
        with PreparationProgramCache().activate():
            for idx, (mode, total_q, batch, kv_len, splits) in enumerate(cases):
                torch.manual_seed(600 + idx)
                pages_per_req = (kv_len + page_size - 1) // page_size
                num_pages = batch * pages_per_req + 4
                caps = _caps(
                    mode=mode,
                    q_dtype=q_dtype,
                    kv_dtype=kv_dtype,
                    heads=heads,
                    max_total_q=total_q,
                    max_batch=batch,
                    max_cache_tokens=kv_len,
                    num_cache_pages=num_pages,
                    page_size=page_size,
                    device=dev,
                )
                q = (
                    torch.randn((total_q, heads, head_dim), dtype=q_dtype, device=dev)
                    * 0.25
                )
                kv_bf16 = (
                    torch.randn(
                        (num_pages, page_size, head_dim),
                        dtype=torch.bfloat16,
                        device=dev,
                    )
                    * 0.25
                )
                kv_scale = (
                    torch.tensor([0.5], dtype=torch.float32, device=dev)
                    if kv_dtype == torch.float8_e4m3fn
                    else None
                )
                q_scale = (
                    torch.tensor([0.5], dtype=torch.float32, device=dev)
                    if q_dtype != kv_dtype
                    else None
                )
                kv_cache = (
                    (kv_bf16.float() / kv_scale.item()).to(torch.float8_e4m3fn)
                    if kv_dtype == torch.float8_e4m3fn
                    else kv_bf16
                )
                page_table = (
                    torch.arange(batch * pages_per_req, dtype=torch.int32, device=dev)
                    .reshape(batch, pages_per_req)
                    .contiguous()
                )
                cache_seqlens = torch.full(
                    (batch,), kv_len, dtype=torch.int32, device=dev
                )
                q_per_req = total_q // batch
                cu_seqlens_q = torch.arange(
                    0, total_q + 1, q_per_req, dtype=torch.int32, device=dev
                )
                output = torch.full(
                    (total_q, heads, v_dim),
                    float("nan"),
                    dtype=torch.bfloat16,
                    device=dev,
                )

                p = dense_mla.plan(caps)
                st = p._materialize(
                    SimpleNamespace(config=DenseMlaConfig(max_splits=splits)), detected
                )
                forward_cubins.append(st._compiled["forward"])
                merge_cubins.append(st._compiled["merge"])
                if q_dtype != kv_dtype:
                    quant_cubins.append(st._compiled["quantizer"])

                (sp,) = st.scratch_specs()
                scratch = torch.empty(sp.shape, dtype=sp.dtype, device=dev)
                binding = st.bind(
                    q=q,
                    kv_cache=kv_cache,
                    output=output,
                    page_table=page_table,
                    cache_seqlens=cache_seqlens,
                    cu_seqlens_q=cu_seqlens_q,
                    kv_scale=kv_scale,
                    q_scale=q_scale,
                    scratch=scratch,
                )
                st.prime(binding)
                st.run(binding)
                torch.cuda.synchronize()

                ref_out, _ = dense_mla_reference(
                    q,
                    kv_cache,
                    page_table,
                    cache_seqlens,
                    cu_seqlens_q,
                    kv_scale=kv_scale,
                    q_scale=q_scale,
                )
                assert torch.isfinite(output).all()
                cos = float(
                    torch.nn.functional.cosine_similarity(
                        output.float().flatten(), ref_out.float().flatten(), dim=0
                    ).item()
                )
                assert cos >= 0.999, f"case={cases[idx]} cos={cos:.6f}"

                # CUDAGraph replay on the last bucket with NaN-poisoned output.
                if idx == len(cases) - 1:
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        st.run(binding)
                    output.fill_(float("nan"))
                    scratch.fill_(0x5A)
                    g.replay()
                    torch.cuda.synchronize()
                    assert torch.isfinite(output).all()
                    cos_g = float(
                        torch.nn.functional.cosine_similarity(
                            output.float().flatten(), ref_out.float().flatten(), dim=0
                        ).item()
                    )
                    assert cos_g >= 0.999

            assert len({id(c) for c in forward_cubins}) == 1
            assert len({id(c) for c in merge_cubins}) == 1
            expected_objs = 3 if q_dtype != kv_dtype else 2
            if q_dtype != kv_dtype:
                assert len({id(c) for c in quant_cubins}) == 1
            assert len(list(cache_dir.rglob("*.o"))) == expected_objs
    finally:
        b12x_comp.clear_compile_cache()
        dm_kernel.clear_dense_mla_kernel_caches()
