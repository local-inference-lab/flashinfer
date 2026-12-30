"""CPU contract and GB10 CUDA parity tests for SM121 varlen attention defaults."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from b12x.attention import varlen
from b12x.attention.varlen._tuning import (
    TUNING,
    VarlenAttentionConfig,
    VarlenAttentionQuery,
)
from b12x.preparation import (
    DeviceIdentity,
    PreparationSession,
    PreparedCall,
    detect_device,
    require_prepared,
)

from ..conftest import require_b12x

SM121 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
SM120 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000")
SM103 = DeviceIdentity("nvidia", (10, 3), 148, "SM103")


def _query(
    *,
    variant: str = "varlen",
    dtype: str = "bfloat16",
    causal: bool = True,
    batch_size: int = 1,
    q_heads: int = 16,
    kv_heads: int = 16,
    q_head_dim: int = 192,
    v_head_dim: int = 128,
    query_rows: int | None = None,
    kv_rows: int | None = None,
    max_seqlen_q: int = 2048,
    max_seqlen_k: int = 2048,
    math_mode: str = "flash",
    window_size_left: int = -1,
    window_size_right: int = -1,
    block_sparse: bool = False,
    block_tile_m: int = 0,
    block_tile_n: int = 0,
    autotune_effort: str = "default",
) -> VarlenAttentionQuery:
    return VarlenAttentionQuery(
        variant=variant,
        dtype=dtype,
        causal=causal,
        batch_size=batch_size,
        q_heads=q_heads,
        kv_heads=kv_heads,
        q_head_dim=q_head_dim,
        v_head_dim=v_head_dim,
        query_rows=batch_size * max_seqlen_q if query_rows is None else query_rows,
        kv_rows=batch_size * max_seqlen_k if kv_rows is None else kv_rows,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        math_mode=math_mode,
        window_size_left=window_size_left,
        window_size_right=window_size_right,
        block_sparse=block_sparse,
        block_tile_m=block_tile_m,
        block_tile_n=block_tile_n,
        autotune_effort=autotune_effort,
    )


def _assert_contract(
    query: VarlenAttentionQuery,
    device: DeviceIdentity | None,
) -> VarlenAttentionConfig:
    TUNING.validate_query(query, device)
    cfg = TUNING.default_config(query, device)
    TUNING.validate_config(query, cfg, device)
    TUNING.parameter_space(query, device).validate(TUNING.config_payload(cfg))
    for effort in ("off", "default", "audit"):
        active = replace(query, autotune_effort=effort)
        choices = {cand for _, cand in TUNING.choices(active, device)}
        assert cfg in choices, (effort, device, query, cfg)
        if effort == "off":
            assert choices == {cfg}
    return cfg


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("kwargs", "want_tile"),
    [
        # D=192/128 BF16 causal prefill (full-context, chunked, and sliding-window).
        (
            dict(q_head_dim=192, v_head_dim=128, max_seqlen_q=512, max_seqlen_k=512),
            (128, 48),
        ),
        (
            dict(q_head_dim=192, v_head_dim=128, max_seqlen_q=2048, max_seqlen_k=2048),
            (128, 48),
        ),
        (
            dict(q_head_dim=192, v_head_dim=128, max_seqlen_q=256, max_seqlen_k=4096),
            (128, 48),
        ),
        (
            dict(
                q_head_dim=192,
                v_head_dim=128,
                max_seqlen_q=4096,
                max_seqlen_k=4096,
                window_size_left=512,
            ),
            (128, 48),
        ),
        (
            dict(
                variant="batched",
                q_head_dim=192,
                v_head_dim=128,
                max_seqlen_q=2048,
                max_seqlen_k=2048,
            ),
            (128, 48),
        ),
        # D=256/256 full-context causal prefill: (64, 64) for BF16 Lk>=1536 and B*Hq>=16,
        # (64, 48) for 1024<=Lk<1536, narrow B*Hq<16, or FP16.
        (
            dict(
                q_head_dim=256,
                v_head_dim=256,
                q_heads=16,
                kv_heads=4,
                max_seqlen_q=1024,
                max_seqlen_k=1024,
            ),
            (64, 48),
        ),
        (
            dict(
                q_head_dim=256,
                v_head_dim=256,
                q_heads=16,
                kv_heads=4,
                max_seqlen_q=1536,
                max_seqlen_k=1536,
            ),
            (64, 64),
        ),
        (
            dict(
                q_head_dim=256,
                v_head_dim=256,
                q_heads=16,
                kv_heads=4,
                max_seqlen_q=128,
                max_seqlen_k=4096,
            ),
            (64, 64),
        ),
        (
            dict(
                q_head_dim=256,
                v_head_dim=256,
                q_heads=8,
                kv_heads=2,
                max_seqlen_q=4096,
                max_seqlen_k=4096,
            ),
            (64, 48),
        ),
        (
            dict(
                q_head_dim=256,
                v_head_dim=256,
                batch_size=2,
                q_heads=8,
                kv_heads=2,
                max_seqlen_q=2048,
                max_seqlen_k=2048,
            ),
            (64, 64),
        ),
        (
            dict(
                dtype="float16",
                q_head_dim=256,
                v_head_dim=256,
                q_heads=16,
                kv_heads=4,
                max_seqlen_q=4096,
                max_seqlen_k=4096,
            ),
            (64, 48),
        ),
    ],
)
def test_sm121_varlen_causal_defaults_and_autotuner_reachability(
    kwargs: dict[str, object],
    want_tile: tuple[int, int],
) -> None:
    q = _query(**kwargs)
    cfg = _assert_contract(q, SM121)
    assert (cfg.tile_m, cfg.tile_n) == want_tile


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("kwargs", "want_tile"),
    [
        # D=192/128 boundaries: short Lk < 512, FP16, non-causal, block_sparse stay (128, 64).
        (
            dict(q_head_dim=192, v_head_dim=128, max_seqlen_q=256, max_seqlen_k=256),
            (128, 64),
        ),
        (
            dict(
                dtype="float16",
                q_head_dim=192,
                v_head_dim=128,
                max_seqlen_q=2048,
                max_seqlen_k=2048,
            ),
            (128, 64),
        ),
        (
            dict(
                causal=False,
                q_head_dim=192,
                v_head_dim=128,
                max_seqlen_q=2048,
                max_seqlen_k=2048,
            ),
            (128, 64),
        ),
        (
            dict(
                block_sparse=True,
                block_tile_m=128,
                block_tile_n=64,
                q_head_dim=192,
                v_head_dim=128,
                max_seqlen_q=2048,
                max_seqlen_k=2048,
            ),
            (128, 64),
        ),
        # D=256/256 boundaries: short Lk < 1024, sliding-window, non-causal, block_sparse.
        (
            dict(
                q_head_dim=256,
                v_head_dim=256,
                q_heads=16,
                kv_heads=4,
                max_seqlen_q=768,
                max_seqlen_k=768,
            ),
            (64, 32),
        ),
        (
            dict(
                q_head_dim=256,
                v_head_dim=256,
                q_heads=16,
                kv_heads=4,
                max_seqlen_q=4096,
                max_seqlen_k=4096,
                window_size_left=512,
            ),
            (64, 32),
        ),
        (
            dict(
                causal=False,
                q_head_dim=256,
                v_head_dim=256,
                q_heads=16,
                kv_heads=4,
                max_seqlen_q=4096,
                max_seqlen_k=4096,
            ),
            (64, 48),
        ),
        (
            dict(
                block_sparse=True,
                block_tile_m=64,
                block_tile_n=32,
                q_head_dim=256,
                v_head_dim=256,
                q_heads=16,
                kv_heads=4,
                max_seqlen_q=4096,
                max_seqlen_k=4096,
            ),
            (64, 32),
        ),
        # Asymmetric v_head_dim and right-only local windows stay unchanged on SM121.
        (
            dict(
                q_head_dim=192,
                v_head_dim=64,
                max_seqlen_q=2048,
                max_seqlen_k=2048,
            ),
            (128, 64),
        ),
        (
            dict(
                q_head_dim=256,
                v_head_dim=128,
                q_heads=16,
                kv_heads=4,
                max_seqlen_q=4096,
                max_seqlen_k=4096,
            ),
            (64, 32),
        ),
        (
            dict(
                q_head_dim=256,
                v_head_dim=256,
                q_heads=16,
                kv_heads=4,
                max_seqlen_q=4096,
                max_seqlen_k=4096,
                window_size_right=512,
            ),
            (64, 32),
        ),
        # Multi-wave causal D=128 and non-causal D=64/128 stay unchanged on SM121.
        (
            dict(q_head_dim=128, v_head_dim=128, max_seqlen_q=2048, max_seqlen_k=2048),
            (128, 64),
        ),
        (
            dict(
                q_head_dim=128,
                v_head_dim=128,
                q_heads=16,
                kv_heads=4,
                max_seqlen_q=256,
                max_seqlen_k=4096,
            ),
            (128, 64),
        ),
        (
            dict(
                q_head_dim=128,
                v_head_dim=128,
                batch_size=4,
                q_heads=16,
                kv_heads=4,
                max_seqlen_q=64,
                max_seqlen_k=2048,
            ),
            (128, 64),
        ),
        (
            dict(
                causal=False,
                q_head_dim=64,
                v_head_dim=64,
                max_seqlen_q=2048,
                max_seqlen_k=2048,
            ),
            (128, 128),
        ),
        (
            dict(
                causal=False,
                q_head_dim=64,
                v_head_dim=64,
                q_heads=16,
                kv_heads=16,
                max_seqlen_q=128,
                max_seqlen_k=2048,
            ),
            (128, 128),
        ),
        (
            dict(
                causal=False,
                q_head_dim=128,
                v_head_dim=128,
                q_heads=16,
                kv_heads=16,
                max_seqlen_q=128,
                max_seqlen_k=2048,
            ),
            (128, 64),
        ),
        # Unaligned or out-of-range causal D<=128 dims stay unchanged on SM121.
        (
            dict(
                q_head_dim=72,
                v_head_dim=72,
                q_heads=16,
                kv_heads=16,
                max_seqlen_q=128,
                max_seqlen_k=2048,
            ),
            (128, 64),
        ),
        (
            dict(
                q_head_dim=16,
                v_head_dim=16,
                q_heads=16,
                kv_heads=4,
                max_seqlen_q=128,
                max_seqlen_k=1024,
            ),
            (128, 128),
        ),
        (
            dict(
                q_head_dim=64,
                v_head_dim=128,
                q_heads=16,
                kv_heads=4,
                max_seqlen_q=1024,
                max_seqlen_k=1024,
            ),
            (128, 128),
        ),
        # Non-causal D=72 boundaries: short max_seqlen (< 1536), dense small-segment
        # batches (kv_rows < 1024 * batch_size), FP16, local windows, eager_bf16,
        # asymmetric v_head_dim, and block_sparse stay (128, 64).
        (
            dict(
                causal=False,
                q_head_dim=72,
                v_head_dim=72,
                q_heads=16,
                kv_heads=16,
                max_seqlen_q=1024,
                max_seqlen_k=1024,
            ),
            (128, 64),
        ),
        (
            dict(
                causal=False,
                q_head_dim=72,
                v_head_dim=72,
                q_heads=16,
                kv_heads=16,
                max_seqlen_q=1024,
                max_seqlen_k=4096,
            ),
            (128, 64),
        ),
        (
            dict(
                causal=False,
                q_head_dim=72,
                v_head_dim=72,
                batch_size=8,
                q_heads=16,
                kv_heads=16,
                query_rows=2048,
                kv_rows=2048,
                max_seqlen_q=2048,
                max_seqlen_k=2048,
            ),
            (128, 64),
        ),
        (
            dict(
                causal=False,
                dtype="float16",
                q_head_dim=72,
                v_head_dim=72,
                q_heads=16,
                kv_heads=16,
                max_seqlen_q=2048,
                max_seqlen_k=2048,
            ),
            (128, 64),
        ),
        (
            dict(
                causal=False,
                q_head_dim=72,
                v_head_dim=72,
                q_heads=16,
                kv_heads=16,
                max_seqlen_q=2048,
                max_seqlen_k=2048,
                window_size_left=512,
            ),
            (128, 64),
        ),
        (
            dict(
                causal=False,
                q_head_dim=72,
                v_head_dim=72,
                q_heads=16,
                kv_heads=16,
                max_seqlen_q=2048,
                max_seqlen_k=2048,
                window_size_right=512,
            ),
            (128, 64),
        ),
        (
            dict(
                causal=False,
                math_mode="eager_bf16",
                q_head_dim=72,
                v_head_dim=72,
                q_heads=16,
                kv_heads=16,
                max_seqlen_q=4096,
                max_seqlen_k=4096,
            ),
            (128, 64),
        ),
        (
            dict(
                causal=False,
                q_head_dim=72,
                v_head_dim=64,
                q_heads=16,
                kv_heads=16,
                max_seqlen_q=2048,
                max_seqlen_k=2048,
            ),
            (128, 64),
        ),
    ],
)
def test_sm121_varlen_preserves_unqualified_boundaries(
    kwargs: dict[str, object],
    want_tile: tuple[int, int],
) -> None:
    q = _query(**kwargs)
    cfg = _assert_contract(q, SM121)
    assert (cfg.tile_m, cfg.tile_n) == want_tile


@pytest.mark.cpu_only
@pytest.mark.parametrize("device", (SM120, SM103, None))
def test_non_sm121_defaults_remain_unchanged(device: DeviceIdentity | None) -> None:
    q192 = _query(q_head_dim=192, v_head_dim=128, max_seqlen_q=2048, max_seqlen_k=2048)
    assert TUNING.default_config(q192, device) == VarlenAttentionConfig(
        tile_m=128, tile_n=64
    )
    q256 = _query(
        q_head_dim=256,
        v_head_dim=256,
        q_heads=16,
        kv_heads=4,
        max_seqlen_q=4096,
        max_seqlen_k=4096,
    )
    assert TUNING.default_config(q256, device) == VarlenAttentionConfig(
        tile_m=64, tile_n=32
    )
    q64_multi = _query(
        q_head_dim=64,
        v_head_dim=64,
        q_heads=16,
        kv_heads=4,
        max_seqlen_q=2048,
        max_seqlen_k=2048,
    )
    assert TUNING.default_config(q64_multi, device) == VarlenAttentionConfig(
        tile_m=128, tile_n=128
    )
    q64_swave = _query(
        q_head_dim=64,
        v_head_dim=64,
        q_heads=16,
        kv_heads=4,
        max_seqlen_q=128,
        max_seqlen_k=4096,
    )
    assert TUNING.default_config(q64_swave, device) == VarlenAttentionConfig(
        tile_m=128, tile_n=128
    )
    q128_swave = _query(
        q_head_dim=128,
        v_head_dim=128,
        q_heads=16,
        kv_heads=4,
        max_seqlen_q=128,
        max_seqlen_k=4096,
    )
    assert TUNING.default_config(q128_swave, device) == VarlenAttentionConfig(
        tile_m=128, tile_n=64
    )
    q72_vis = _query(
        causal=False,
        q_head_dim=72,
        v_head_dim=72,
        batch_size=4,
        q_heads=16,
        kv_heads=16,
        query_rows=4096,
        kv_rows=4096,
        max_seqlen_q=4096,
        max_seqlen_k=4096,
    )
    assert TUNING.default_config(q72_vis, device) == VarlenAttentionConfig(
        tile_m=128, tile_n=64
    )


@pytest.mark.cpu_only
def test_window_size_left_key_separation_and_validation() -> None:
    full = _query(
        q_head_dim=256,
        v_head_dim=256,
        q_heads=16,
        kv_heads=4,
        max_seqlen_q=4096,
        max_seqlen_k=4096,
        window_size_left=-1,
    )
    swa = replace(full, window_size_left=512)
    assert TUNING.encode_query(full) != TUNING.encode_query(swa)
    with pytest.raises(ValueError, match="window_size_left"):
        TUNING.validate_query(replace(full, window_size_left=-2), SM121)
    with pytest.raises(ValueError, match="window_size_left"):
        TUNING.validate_query(replace(full, window_size_left=True), SM121)
    swa_right = replace(full, window_size_right=512)
    assert TUNING.encode_query(full) != TUNING.encode_query(swa_right)
    with pytest.raises(ValueError, match="window_size_right"):
        TUNING.validate_query(replace(full, window_size_right=-2), SM121)
    with pytest.raises(ValueError, match="window_size_right"):
        TUNING.validate_query(replace(full, window_size_right=True), SM121)


@pytest.mark.parametrize(
    ("hq", "hkv", "dq", "dv", "seq", "dtype", "window", "want_tile"),
    [
        (16, 16, 192, 128, 1024, torch.bfloat16, None, (128, 48)),
        (16, 16, 192, 128, 1024, torch.bfloat16, (512, 0), (128, 48)),
        (16, 4, 256, 256, 1024, torch.bfloat16, None, (64, 48)),
        (16, 4, 256, 256, 2048, torch.bfloat16, None, (64, 64)),
        (16, 4, 256, 256, 2048, torch.float16, None, (64, 48)),
        (16, 4, 256, 256, 2048, torch.bfloat16, (512, 0), (64, 32)),
    ],
)
def test_sm121_varlen_default_cudagraph_and_reference_parity(
    hq: int,
    hkv: int,
    dq: int,
    dv: int,
    seq: int,
    dtype: torch.dtype,
    window: tuple[int, int] | None,
    want_tile: tuple[int, int],
) -> None:
    device = torch.device(require_b12x())
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    identity = detect_device(device).identity
    if identity.compute_capability != (12, 1):
        pytest.skip("SM121 varlen default parity test requires SM121")

    gen = torch.Generator(device=device).manual_seed(20261212 + dq + seq)
    q = (torch.randn((seq, hq, dq), device=device, generator=gen) * 0.25).to(dtype)
    k = (torch.randn((seq, hkv, dq), device=device, generator=gen) * 0.25).to(dtype)
    v = (torch.randn((seq, hkv, dv), device=device, generator=gen) * 0.25).to(dtype)
    cu = torch.tensor([0, seq], device=device, dtype=torch.int32)
    out_def = torch.full((seq, hq, dv), float("nan"), device=device, dtype=dtype)
    out_graph = torch.full((seq, hq, dv), float("nan"), device=device, dtype=dtype)
    out_base = torch.full((seq, hq, dv), float("nan"), device=device, dtype=dtype)

    base_tile = (128, 64) if dq == 192 else (64, 32)
    def_plan = varlen.plan(
        q,
        k,
        v,
        cu,
        cu,
        max_seqlen_q=seq,
        max_seqlen_k=seq,
        causal=True,
        window_size=window,
    )
    def_cfg = TUNING.default_config(def_plan.query, identity)
    assert (def_cfg.tile_m, def_cfg.tile_n) == want_tile

    base_plan = varlen.plan(
        q,
        k,
        v,
        cu,
        cu,
        max_seqlen_q=seq,
        max_seqlen_k=seq,
        causal=True,
        window_size=window,
        override=VarlenAttentionConfig(tile_m=base_tile[0], tile_n=base_tile[1]),
    )

    def _mk(out_buf):
        def _prep(st):
            (spec,) = st.scratch_plan.scratch_specs()
            sc = torch.empty(spec.shape, dtype=spec.dtype, device=device)
            b = st.bind(
                scratch=sc,
                q=q,
                k=k,
                v=v,
                cu_seqlens_q=cu,
                cu_seqlens_k=cu,
                out=out_buf,
                max_seqlen_q=seq,
                max_seqlen_k=seq,
            )
            return PreparedCall(
                run=lambda: st.run(b), owners=(q, k, v, cu, out_buf, sc)
            )

        return _prep

    with PreparationSession(device=device, autotune=False) as session:
        session.prepare(
            (
                def_plan.request(name="sm121_def", prepare_call=_mk(out_def)),
                base_plan.request(name="legacy_base", prepare_call=_mk(out_base)),
            )
        )
        st_def = require_prepared(def_plan, "attention.varlen", device)
        st_base = require_prepared(base_plan, "attention.varlen", device)
        (spec_def,) = st_def.scratch_plan.scratch_specs()
        (spec_base,) = st_base.scratch_plan.scratch_specs()
        sc_def = torch.empty(spec_def.shape, dtype=spec_def.dtype, device=device)
        sc_base = torch.empty(spec_base.shape, dtype=spec_base.dtype, device=device)

        b_def = varlen.bind(
            def_plan,
            scratch=sc_def,
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=cu,
            cu_seqlens_k=cu,
            out=out_def,
            max_seqlen_q=seq,
            max_seqlen_k=seq,
        )
        b_base = varlen.bind(
            base_plan,
            scratch=sc_base,
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=cu,
            cu_seqlens_k=cu,
            out=out_base,
            max_seqlen_q=seq,
            max_seqlen_k=seq,
        )
        varlen.run(b_def)
        varlen.run(b_base)
        torch.cuda.synchronize()
        assert torch.isfinite(out_def).all()
        assert torch.isfinite(out_base).all()

        b_graph = varlen.bind(
            def_plan,
            scratch=sc_def,
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=cu,
            cu_seqlens_k=cu,
            out=out_graph,
            max_seqlen_q=seq,
            max_seqlen_k=seq,
        )
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            varlen.run(b_graph)
        out_graph.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        assert torch.isfinite(out_graph).all()
        torch.testing.assert_close(out_graph, out_def, atol=0.0, rtol=0.0)
        tol = 1.5e-2 if dtype == torch.bfloat16 else 3e-3
        torch.testing.assert_close(out_def, out_base, atol=tol, rtol=tol)


def _fp32_varlen_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_q_list: list[int],
    cu_k_list: list[int],
    *,
    causal: bool,
    window: tuple[int, int] | None,
) -> torch.Tensor:
    hq = q.shape[1]
    hkv = k.shape[1]
    group = hq // hkv
    scale = q.shape[-1] ** -0.5
    out = torch.zeros(
        (cu_q_list[-1], hq, v.shape[-1]), dtype=torch.float32, device=q.device
    )
    for b in range(len(cu_q_list) - 1):
        qs, qe = cu_q_list[b], cu_q_list[b + 1]
        ks, ke = cu_k_list[b], cu_k_list[b + 1]
        if qe == qs:
            continue
        qb = q[qs:qe].float().transpose(0, 1)
        kb = k[ks:ke].float().repeat_interleave(group, dim=1).transpose(0, 1)
        vb = v[ks:ke].float().repeat_interleave(group, dim=1).transpose(0, 1)
        scores = torch.matmul(qb, kb.transpose(-2, -1)) * scale
        lq, lk = qe - qs, ke - ks
        q_pos = torch.arange(lq, device=q.device)[:, None] + (lk - lq)
        k_pos = torch.arange(lk, device=q.device)[None, :]
        mask = torch.zeros((lq, lk), dtype=torch.bool, device=q.device)
        if causal:
            mask |= k_pos > q_pos
        if window is not None:
            left, right = window
            if left >= 0:
                mask |= k_pos < (q_pos - left)
            if right >= 0:
                mask |= k_pos > (q_pos + right)
        if mask.any():
            scores = scores.masked_fill(mask[None, :, :], float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        out[qs:qe] = torch.matmul(probs, vb).transpose(0, 1)
    return out


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("kwargs", "want_tile"),
    [
        # Single-wave causal D<=128 (cta_64 <= 48) -> (64, 80).
        (
            dict(
                q_head_dim=128,
                v_head_dim=128,
                q_heads=16,
                kv_heads=4,
                max_seqlen_q=128,
                max_seqlen_k=4096,
            ),
            (64, 80),
        ),
        (
            dict(
                q_head_dim=128,
                v_head_dim=128,
                q_heads=24,
                kv_heads=4,
                max_seqlen_q=128,
                max_seqlen_k=4096,
            ),
            (64, 80),
        ),
        (
            dict(
                q_head_dim=128,
                v_head_dim=128,
                q_heads=32,
                kv_heads=8,
                max_seqlen_q=64,
                max_seqlen_k=4096,
            ),
            (64, 80),
        ),
        (
            dict(
                q_head_dim=128,
                v_head_dim=128,
                q_heads=48,
                kv_heads=8,
                max_seqlen_q=64,
                max_seqlen_k=2048,
            ),
            (64, 80),
        ),
        (
            dict(
                q_head_dim=128,
                v_head_dim=128,
                q_heads=8,
                kv_heads=2,
                max_seqlen_q=256,
                max_seqlen_k=4096,
            ),
            (64, 80),
        ),
        (
            dict(
                q_head_dim=128,
                v_head_dim=128,
                batch_size=2,
                q_heads=12,
                kv_heads=4,
                max_seqlen_q=128,
                max_seqlen_k=4096,
            ),
            (64, 80),
        ),
        (
            dict(
                dtype="float16",
                q_head_dim=128,
                v_head_dim=128,
                q_heads=16,
                kv_heads=4,
                max_seqlen_q=128,
                max_seqlen_k=4096,
            ),
            (64, 80),
        ),
        (
            dict(
                variant="batched",
                q_head_dim=128,
                v_head_dim=128,
                q_heads=16,
                kv_heads=4,
                max_seqlen_q=128,
                max_seqlen_k=4096,
            ),
            (64, 80),
        ),
        (
            dict(
                q_head_dim=128,
                v_head_dim=64,
                q_heads=16,
                kv_heads=4,
                max_seqlen_q=128,
                max_seqlen_k=2048,
            ),
            (64, 80),
        ),
        (
            dict(
                q_head_dim=112,
                v_head_dim=112,
                q_heads=16,
                kv_heads=4,
                max_seqlen_q=128,
                max_seqlen_k=2048,
            ),
            (64, 80),
        ),
        (
            dict(
                q_head_dim=96,
                v_head_dim=96,
                q_heads=16,
                kv_heads=4,
                max_seqlen_q=128,
                max_seqlen_k=2048,
            ),
            (64, 80),
        ),
        (
            dict(
                q_head_dim=80,
                v_head_dim=80,
                q_heads=16,
                kv_heads=4,
                max_seqlen_q=128,
                max_seqlen_k=2048,
            ),
            (64, 80),
        ),
        (
            dict(
                q_head_dim=64,
                v_head_dim=64,
                q_heads=16,
                kv_heads=4,
                max_seqlen_q=128,
                max_seqlen_k=4096,
            ),
            (64, 80),
        ),
        (
            dict(
                q_head_dim=48,
                v_head_dim=48,
                q_heads=16,
                kv_heads=4,
                max_seqlen_q=128,
                max_seqlen_k=2048,
            ),
            (64, 80),
        ),
        (
            dict(
                q_head_dim=32,
                v_head_dim=32,
                q_heads=16,
                kv_heads=4,
                max_seqlen_q=128,
                max_seqlen_k=2048,
            ),
            (64, 80),
        ),
        (
            dict(
                q_head_dim=64,
                v_head_dim=32,
                q_heads=16,
                kv_heads=4,
                max_seqlen_q=128,
                max_seqlen_k=2048,
            ),
            (64, 80),
        ),
        # Multi-wave causal D<=64 (cta_64 > 48) -> (128, 64).
        (
            dict(
                q_head_dim=64,
                v_head_dim=64,
                q_heads=16,
                kv_heads=4,
                max_seqlen_q=256,
                max_seqlen_k=256,
            ),
            (128, 64),
        ),
        (
            dict(
                q_head_dim=64,
                v_head_dim=64,
                q_heads=16,
                kv_heads=4,
                max_seqlen_q=2048,
                max_seqlen_k=2048,
                window_size_left=512,
            ),
            (128, 64),
        ),
        (
            dict(
                dtype="float16",
                q_head_dim=64,
                v_head_dim=64,
                q_heads=16,
                kv_heads=4,
                max_seqlen_q=1024,
                max_seqlen_k=1024,
            ),
            (128, 64),
        ),
        (
            dict(
                variant="batched",
                q_head_dim=64,
                v_head_dim=64,
                q_heads=16,
                kv_heads=4,
                max_seqlen_q=1024,
                max_seqlen_k=1024,
            ),
            (128, 64),
        ),
        (
            dict(
                q_head_dim=48,
                v_head_dim=48,
                q_heads=16,
                kv_heads=4,
                max_seqlen_q=1024,
                max_seqlen_k=1024,
            ),
            (128, 64),
        ),
        (
            dict(
                q_head_dim=32,
                v_head_dim=32,
                q_heads=16,
                kv_heads=4,
                max_seqlen_q=1024,
                max_seqlen_k=1024,
            ),
            (128, 64),
        ),
        # Non-causal BF16 D=72 vision attention -> (128, 128).
        (
            dict(
                causal=False,
                q_head_dim=72,
                v_head_dim=72,
                q_heads=16,
                kv_heads=16,
                max_seqlen_q=1536,
                max_seqlen_k=1536,
            ),
            (128, 128),
        ),
        (
            dict(
                causal=False,
                q_head_dim=72,
                v_head_dim=72,
                batch_size=4,
                q_heads=16,
                kv_heads=16,
                query_rows=4096,
                kv_rows=4096,
                max_seqlen_q=4096,
                max_seqlen_k=4096,
            ),
            (128, 128),
        ),
        (
            dict(
                causal=False,
                q_head_dim=72,
                v_head_dim=72,
                batch_size=4,
                q_heads=16,
                kv_heads=16,
                query_rows=16384,
                kv_rows=16384,
                max_seqlen_q=16384,
                max_seqlen_k=16384,
            ),
            (128, 128),
        ),
        (
            dict(
                variant="batched",
                causal=False,
                q_head_dim=72,
                v_head_dim=72,
                q_heads=16,
                kv_heads=16,
                max_seqlen_q=2048,
                max_seqlen_k=2048,
            ),
            (128, 128),
        ),
    ],
)
def test_sm121_varlen_d64_d128_and_vision_d72_defaults_and_reachability(
    kwargs: dict[str, object],
    want_tile: tuple[int, int],
) -> None:
    q = _query(**kwargs)
    cfg = _assert_contract(q, SM121)
    assert (cfg.tile_m, cfg.tile_n) == want_tile


@pytest.mark.cpu_only
def test_sm121_varlen_default_contract_matrix_parameter_space_valid() -> None:
    for device in (SM121, SM120, SM103, None):
        for variant in ("varlen", "batched"):
            for dtype in ("bfloat16", "float16"):
                for causal in (True, False):
                    for qd, vd in (
                        (32, 32),
                        (48, 48),
                        (64, 32),
                        (64, 64),
                        (72, 72),
                        (80, 80),
                        (96, 96),
                        (112, 112),
                        (128, 64),
                        (128, 128),
                        (192, 128),
                        (256, 256),
                    ):
                        for b, hq, lq, lk in (
                            (1, 8, 64, 2048),
                            (1, 16, 128, 4096),
                            (1, 32, 64, 4096),
                            (1, 16, 2048, 2048),
                            (4, 16, 4096, 4096),
                        ):
                            q = _query(
                                variant=variant,
                                dtype=dtype,
                                causal=causal,
                                batch_size=b,
                                q_heads=hq,
                                kv_heads=hq if not causal else max(1, hq // 4),
                                q_head_dim=qd,
                                v_head_dim=vd,
                                query_rows=b * lq,
                                kv_rows=b * lk,
                                max_seqlen_q=lq,
                                max_seqlen_k=lk,
                            )
                            TUNING.validate_query(q, device)
                            cfg = TUNING.default_config(q, device)
                            TUNING.validate_config(q, cfg, device)
                            TUNING.parameter_space(q, device).validate(
                                TUNING.config_payload(cfg)
                            )


@pytest.mark.parametrize(
    (
        "hq",
        "hkv",
        "dq",
        "dv",
        "cap_q",
        "cap_k",
        "cu_q_list",
        "cu_k_list",
        "max_q",
        "max_k",
        "causal",
        "dtype",
        "window",
        "want_tile",
        "base_tile",
    ),
    [
        # Single-wave causal D=128 full & partial-live (BF16 and FP16).
        (
            16,
            4,
            128,
            128,
            128,
            2048,
            [0, 128],
            [0, 2048],
            128,
            2048,
            True,
            torch.bfloat16,
            None,
            (64, 80),
            (128, 64),
        ),
        (
            16,
            4,
            128,
            128,
            128,
            2048,
            [0, 64],
            [0, 2048],
            128,
            2048,
            True,
            torch.bfloat16,
            None,
            (64, 80),
            (128, 64),
        ),
        (
            16,
            4,
            128,
            128,
            128,
            2048,
            [0, 128],
            [0, 2048],
            128,
            2048,
            True,
            torch.float16,
            None,
            (64, 80),
            (128, 64),
        ),
        # Single-wave & multi-wave causal D=64 (full, partial-live, sliding-window, FP16).
        (
            16,
            4,
            64,
            64,
            128,
            2048,
            [0, 128],
            [0, 2048],
            128,
            2048,
            True,
            torch.bfloat16,
            None,
            (64, 80),
            (128, 128),
        ),
        (
            16,
            4,
            64,
            64,
            1024,
            1024,
            [0, 1024],
            [0, 1024],
            1024,
            1024,
            True,
            torch.bfloat16,
            None,
            (128, 64),
            (128, 128),
        ),
        (
            16,
            4,
            64,
            64,
            2048,
            2048,
            [0, 512],
            [0, 512],
            2048,
            2048,
            True,
            torch.bfloat16,
            (512, 0),
            (128, 64),
            (128, 128),
        ),
        (
            16,
            4,
            64,
            64,
            1024,
            1024,
            [0, 1024],
            [0, 1024],
            1024,
            1024,
            True,
            torch.float16,
            None,
            (128, 64),
            (128, 128),
        ),
        # Non-causal BF16 D=72 vision (full single-image and partial-live multi-image).
        (
            16,
            16,
            72,
            72,
            2048,
            2048,
            [0, 2048],
            [0, 2048],
            2048,
            2048,
            False,
            torch.bfloat16,
            None,
            (128, 128),
            (128, 64),
        ),
        (
            16,
            16,
            72,
            72,
            4096,
            4096,
            [0, 1536, 3072, 3072, 3072],
            [0, 1536, 3072, 3072, 3072],
            4096,
            4096,
            False,
            torch.bfloat16,
            None,
            (128, 128),
            (128, 64),
        ),
    ],
)
def test_sm121_varlen_new_regimes_cudagraph_and_reference_parity(
    hq: int,
    hkv: int,
    dq: int,
    dv: int,
    cap_q: int,
    cap_k: int,
    cu_q_list: list[int],
    cu_k_list: list[int],
    max_q: int,
    max_k: int,
    causal: bool,
    dtype: torch.dtype,
    window: tuple[int, int] | None,
    want_tile: tuple[int, int],
    base_tile: tuple[int, int],
) -> None:
    device = torch.device(require_b12x())
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    identity = detect_device(device).identity
    if identity.compute_capability != (12, 1):
        pytest.skip("SM121 varlen default parity test requires SM121")

    gen = torch.Generator(device=device).manual_seed(
        20261213 + dq + cap_q + cu_q_list[-1]
    )
    q = (torch.randn((cap_q, hq, dq), device=device, generator=gen) * 0.25).to(dtype)
    k = (torch.randn((cap_k, hkv, dq), device=device, generator=gen) * 0.25).to(dtype)
    v = (torch.randn((cap_k, hkv, dv), device=device, generator=gen) * 0.25).to(dtype)
    cu_q = torch.tensor(cu_q_list, device=device, dtype=torch.int32)
    cu_k = torch.tensor(cu_k_list, device=device, dtype=torch.int32)
    out_def = torch.full((cap_q, hq, dv), float("nan"), device=device, dtype=dtype)
    out_graph = torch.full((cap_q, hq, dv), float("nan"), device=device, dtype=dtype)
    out_base = torch.full((cap_q, hq, dv), float("nan"), device=device, dtype=dtype)

    def_plan = varlen.plan(
        q,
        k,
        v,
        cu_q,
        cu_k,
        max_seqlen_q=max_q,
        max_seqlen_k=max_k,
        causal=causal,
        window_size=window,
    )
    def_cfg = TUNING.default_config(def_plan.query, identity)
    assert (def_cfg.tile_m, def_cfg.tile_n) == want_tile

    base_plan = varlen.plan(
        q,
        k,
        v,
        cu_q,
        cu_k,
        max_seqlen_q=max_q,
        max_seqlen_k=max_k,
        causal=causal,
        window_size=window,
        override=VarlenAttentionConfig(tile_m=base_tile[0], tile_n=base_tile[1]),
    )

    def _mk(out_buf):
        def _prep(st):
            (spec,) = st.scratch_plan.scratch_specs()
            sc = torch.empty(spec.shape, dtype=spec.dtype, device=device)
            b = st.bind(
                scratch=sc,
                q=q,
                k=k,
                v=v,
                cu_seqlens_q=cu_q,
                cu_seqlens_k=cu_k,
                out=out_buf,
                max_seqlen_q=max_q,
                max_seqlen_k=max_k,
            )
            return PreparedCall(
                run=lambda: st.run(b), owners=(q, k, v, cu_q, cu_k, out_buf, sc)
            )

        return _prep

    live_rows = cu_q_list[-1]
    with PreparationSession(device=device, autotune=False) as session:
        session.prepare(
            (
                def_plan.request(name="sm121_def", prepare_call=_mk(out_def)),
                base_plan.request(name="legacy_base", prepare_call=_mk(out_base)),
            )
        )
        st_def = require_prepared(def_plan, "attention.varlen", device)
        st_base = require_prepared(base_plan, "attention.varlen", device)
        (spec_def,) = st_def.scratch_plan.scratch_specs()
        (spec_base,) = st_base.scratch_plan.scratch_specs()
        sc_def = torch.empty(spec_def.shape, dtype=spec_def.dtype, device=device)
        sc_base = torch.empty(spec_base.shape, dtype=spec_base.dtype, device=device)

        b_def = varlen.bind(
            def_plan,
            scratch=sc_def,
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            out=out_def,
            max_seqlen_q=max_q,
            max_seqlen_k=max_k,
        )
        b_base = varlen.bind(
            base_plan,
            scratch=sc_base,
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            out=out_base,
            max_seqlen_q=max_q,
            max_seqlen_k=max_k,
        )
        varlen.run(b_def)
        varlen.run(b_base)
        torch.cuda.synchronize()
        assert torch.isfinite(out_def[:live_rows]).all()
        assert torch.isfinite(out_base[:live_rows]).all()

        b_graph = varlen.bind(
            def_plan,
            scratch=sc_def,
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            out=out_graph,
            max_seqlen_q=max_q,
            max_seqlen_k=max_k,
        )
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            varlen.run(b_graph)
        out_graph.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        assert torch.isfinite(out_graph[:live_rows]).all()
        torch.testing.assert_close(
            out_graph[:live_rows], out_def[:live_rows], atol=0.0, rtol=0.0
        )
        ref = _fp32_varlen_reference(
            q, k, v, cu_q_list, cu_k_list, causal=causal, window=window
        ).to(dtype)
        tol = 1.5e-2 if dtype == torch.bfloat16 else 3e-3
        torch.testing.assert_close(out_def[:live_rows], ref, atol=tol, rtol=tol)
        torch.testing.assert_close(
            out_def[:live_rows], out_base[:live_rows], atol=tol, rtol=tol
        )


@pytest.mark.cpu_only
def test_varlen_scheduler_l2_cache_size_plumbing_and_compile_spec(monkeypatch) -> None:
    import cutlass

    from b12x.attention._shared.contiguous import api as contiguous_api
    from b12x.attention._shared.contiguous import forward as contiguous_forward

    # ContiguousAttentionForwardKernel validates explicit l2_cache_size and
    # falls back to get_l2_cache_size() when omitted.
    monkeypatch.setattr(contiguous_forward, "get_l2_cache_size", lambda: 24 << 20)
    k_default = contiguous_forward.ContiguousAttentionForwardKernel(
        cutlass.BFloat16, 128, is_causal=True
    )
    assert k_default.l2_cache_size == 24 << 20
    k_explicit = contiguous_forward.ContiguousAttentionForwardKernel(
        cutlass.BFloat16, 128, is_causal=True, l2_cache_size=48 << 20
    )
    assert k_explicit.l2_cache_size == 48 << 20
    for bad in (0, -1, True, 24.5):
        with pytest.raises(ValueError, match="l2_cache_size"):
            contiguous_forward.ContiguousAttentionForwardKernel(
                cutlass.BFloat16, 128, l2_cache_size=bad
            )
        with pytest.raises(ValueError, match="l2_cache_size"):
            contiguous_api._compile_varlen_attention(
                q_shape=(1024, 16, 128),
                k_shape=(1024, 8, 128),
                v_shape=(1024, 8, 128),
                cu_seqlens_q_shape=(2,),
                cu_seqlens_k_shape=(2,),
                dtype=torch.bfloat16,
                causal=True,
                window_size_left=-1,
                window_size_right=-1,
                has_attention_sink_bias=False,
                max_seqlen_q=1024,
                max_seqlen_k=1024,
                tile_m=128,
                tile_n=128,
                l2_cache_size=bad,
            )

    # _compile_varlen_attention passes l2_cache_size into the kernel and keys
    # KernelCompileSpec by resolved_l2_cache_size so different L2 sizes never
    # collide in the disk cache.
    seen: list[tuple[int, object]] = []

    def _fake_compile(launch, *args, **kwargs):
        seen.append((launch._kernel.l2_cache_size, kwargs["compile_spec"]))
        return object()

    monkeypatch.setattr(contiguous_api, "b12x_compile", _fake_compile)
    monkeypatch.setattr(contiguous_api, "attach_programs", lambda obj, *deps: obj)
    monkeypatch.setattr(contiguous_api, "current_cuda_stream", lambda: None)
    monkeypatch.setattr(contiguous_api, "make_ptr", lambda *a, **kw: None)
    contiguous_api.clear_attention_caches()
    try:
        common = dict(
            q_shape=(1024, 16, 128),
            k_shape=(1024, 8, 128),
            v_shape=(1024, 8, 128),
            cu_seqlens_q_shape=(2,),
            cu_seqlens_k_shape=(2,),
            dtype=torch.bfloat16,
            causal=True,
            window_size_left=-1,
            window_size_right=-1,
            has_attention_sink_bias=False,
            max_seqlen_q=1024,
            max_seqlen_k=1024,
            tile_m=128,
            tile_n=128,
            q_stride=(16 * 128, 128, 1),
            k_stride=(8 * 128, 128, 1),
            v_stride=(8 * 128, 128, 1),
        )
        contiguous_api._compile_varlen_attention(**common, l2_cache_size=24 << 20)
        contiguous_api._compile_varlen_attention(**common, l2_cache_size=96 << 20)
        assert len(seen) == 2
        assert seen[0][0] == 24 << 20
        assert seen[1][0] == 96 << 20
        assert seen[0][1].kernel_id == "attention.contiguous.varlen_forward"
        assert seen[0][1].version == 7
        assert seen[0][1].hash_key != seen[1][1].hash_key

        # _get_varlen_attention_plan resolves get_l2_cache_size(device_index)
        # and forwards the identical KernelCompileSpec hash as direct compilation.
        monkeypatch.setattr(
            contiguous_api, "get_l2_cache_size", lambda dev=None: 24 << 20
        )
        contiguous_api._get_varlen_attention_plan(
            common["q_shape"],
            common["k_shape"],
            common["v_shape"],
            common["cu_seqlens_q_shape"],
            common["cu_seqlens_k_shape"],
            0,
            common["dtype"],
            common["causal"],
            common["window_size_left"],
            common["window_size_right"],
            common["has_attention_sink_bias"],
            common["max_seqlen_q"],
            common["max_seqlen_k"],
            common["tile_m"],
            common["tile_n"],
        )
        assert seen[-1][0] == 24 << 20
        assert seen[-1][1].hash_key == seen[0][1].hash_key
    finally:
        contiguous_api.clear_attention_caches()


@pytest.mark.cpu_only
def test_varlen_scheduler_offline_compile_keys_track_device_l2_size() -> None:
    import json
    import subprocess
    import sys

    pytest.importorskip("cutlass")

    probe = """
import json, multiprocessing, os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from b12x._lib import compile_pool
compile_pool._initialize_worker(
    {ordinal}, {cc!r}, "synthetic-uuid", "synthetic GPU", {sms}, 101376, 101376,
    multiprocessing.get_context("spawn").Array("q", (0, 0)),
    l2_cache_size={l2_bytes},
)
from b12x._lib.compile_pool import CompileJob, describe_compilation
from b12x.attention.varlen._tuning import TUNING, VarlenAttentionConfig, VarlenAttentionQuery

query = VarlenAttentionQuery(
    variant="varlen",
    dtype="bfloat16",
    causal=True,
    batch_size=1,
    q_heads=16,
    kv_heads=8,
    q_head_dim=128,
    v_head_dim=128,
    query_rows=8192,
    kv_rows=8192,
    max_seqlen_q=8192,
    max_seqlen_k=8192,
)
invocation = {{
    "q_shape": (8192, 16, 128),
    "k_shape": (8192, 8, 128),
    "v_shape": (8192, 8, 128),
    "cu_seqlens_q_shape": (2,),
    "cu_seqlens_k_shape": (2,),
    "q_stride": (16 * 128, 128, 1),
    "k_stride": (8 * 128, 128, 1),
    "v_stride": (8 * 128, 128, 1),
    "dtype": "bfloat16",
    "causal": True,
    "window_size_left": -1,
    "window_size_right": -1,
    "has_attention_sink_bias": False,
    "max_seqlen_q": 8192,
    "max_seqlen_k": 8192,
    "block_sparse": False,
    "num_q_tiles": 0,
    "total_blocks_cap": 0,
    "per_segment_tiles": False,
}}
cfg = VarlenAttentionConfig(tile_m=128, tile_n=128)
job = CompileJob.create(
    "b12x.attention.varlen._preparation:compile_varlen_attention",
    TUNING.encode_query(query),
    invocation,
    TUNING.encode_config(cfg),
    {ordinal},
)
print(json.dumps(sorted([p.dialect, p.name, p.key] for p in describe_compilation(job).programs)))
"""

    def _run(ordinal: int, cc: tuple[int, int], sms: int, l2_bytes: int):
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                probe.format(ordinal=ordinal, cc=cc, sms=sms, l2_bytes=l2_bytes),
            ],
            capture_output=True,
            text=True,
            timeout=900,
        )
        assert proc.returncode == 0, (
            f"probe failed\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
        return json.loads(proc.stdout.strip().splitlines()[-1])

    gb10_dev0 = _run(0, (12, 1), 48, 24 << 20)
    gb10_dev1 = _run(1, (12, 1), 48, 24 << 20)
    sm120_96m = _run(0, (12, 0), 170, 96 << 20)
    sm120_48m = _run(0, (12, 0), 84, 48 << 20)
    assert gb10_dev0 and gb10_dev0 == gb10_dev1
    assert gb10_dev0 != sm120_96m
    assert sm120_48m != sm120_96m
