"""SM121 (GB10) wide LM head default selection contracts and frozen CUDA-graph parity."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.gemm import bf16_gemv
from b12x.gemm.bf16_gemv._tuning import TUNING, GemvConfig, GemvQuery
from b12x.preparation import DeviceIdentity, PreparationSession, PreparedCall
from b12x.testing.reference.helpers import require_b12x

SM120 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell")
SM121 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")


def _lm_query(**changes) -> GemvQuery:
    base = GemvQuery(
        source_dtype="bfloat16",
        weight_dtype="bfloat16",
        max_rows=32,
        in_features=4096,
        out_features=32768,
        source_contiguous=True,
        source_aligned=True,
        weight_contiguous=True,
        weight_aligned=True,
        output_dtype="bfloat16",
        output_contiguous=True,
        output_aligned=True,
        bias_dtype=None,
        autotune_effort="default",
    )
    return replace(base, **changes)


def _assert_contract_invariants(
    query: GemvQuery, device: DeviceIdentity | None
) -> GemvConfig:
    cfg = TUNING.default_config(query, device)
    TUNING.validate_config(query, cfg, device)
    payload = TUNING.config_payload(cfg)
    TUNING.parameter_space(query, device).validate(payload)
    choices = [c for _, c in TUNING.choices(query, device)]
    assert cfg in choices
    off_cands = [
        c
        for _, c in TUNING.eligible_plan(
            replace(query, autotune_effort="off"), device
        ).candidates
    ]
    assert off_cands == [cfg]
    return cfg


def _expected_sm121_tc_split2(rows: int, n: int, k: int) -> bool:
    if not (32320 <= n <= 1048560 and 2048 <= k <= 5120 and k % 128 == 0):
        return False
    if 9 <= rows <= 16:
        return True
    if not (17 <= rows <= 64):
        return False
    if n >= 131072 and k <= 4096:
        return True
    if rows <= 32:
        return True
    if rows <= 48:
        return k == 2048 or 4096 <= k <= 5120
    return k == 4096


def test_sm121_wide_lm_head_defaults_and_boundaries():
    for output_dtype in ("bfloat16", "float32"):
        for n in (
            32320,
            32768,
            43094,
            43136,
            64640,
            129280,
            131072,
            151936,
            248320,
            262144,
        ):
            for k in (1024, 2048, 3072, 4096, 5120):
                for rows in (9, 12, 16, 17, 24, 32, 33, 48, 49, 64):
                    q = _lm_query(
                        max_rows=rows,
                        out_features=n,
                        in_features=k,
                        output_dtype=output_dtype,
                    )
                    cfg_121 = _assert_contract_invariants(q, SM121)
                    choices_121 = {c for _, c in TUNING.choices(q, SM121)}
                    assert GemvConfig(backend="torch") in choices_121
                    if _expected_sm121_tc_split2(rows, n, k):
                        assert cfg_121 == GemvConfig(backend="tc", split_k=2)
                        if rows >= 17:
                            assert any(c.backend == "prefill" for c in choices_121)
                    elif rows >= 17:
                        expected_tile = (
                            (48, 64, 128, 3, 2) if rows <= 48 else (64, 64, 128, 4, 2)
                        )
                        assert cfg_121 == GemvConfig(
                            backend="prefill", prefill_tile=expected_tile
                        )
                    else:
                        assert cfg_121 == GemvConfig(backend="torch")
                for rows, expected_tile in (
                    (65, (64, 64, 128, 4, 2)),
                    (128, (64, 64, 128, 4, 2)),
                    (129, (128, 64, 128, 4, 2)),
                    (256, (128, 64, 128, 4, 2)),
                ):
                    q = _lm_query(
                        max_rows=rows,
                        out_features=n,
                        in_features=k,
                        output_dtype=output_dtype,
                    )
                    cfg_121 = _assert_contract_invariants(q, SM121)
                    assert cfg_121 == GemvConfig(
                        backend="prefill", prefill_tile=expected_tile
                    )
                    # SM121 keeps backend="torch" unpruned for autotuning.
                    choices_121 = {c for _, c in TUNING.choices(q, SM121)}
                    assert GemvConfig(backend="torch") in choices_121

    # Literal assertions pinning key measured SM121 row/K tier transitions.
    for rows, n, k, expected_cfg in (
        (32, 32320, 3072, GemvConfig(backend="tc", split_k=2)),
        (
            33,
            32320,
            3072,
            GemvConfig(backend="prefill", prefill_tile=(48, 64, 128, 3, 2)),
        ),
        (48, 32320, 5120, GemvConfig(backend="tc", split_k=2)),
        (
            49,
            32320,
            5120,
            GemvConfig(backend="prefill", prefill_tile=(64, 64, 128, 4, 2)),
        ),
        (64, 32320, 4096, GemvConfig(backend="tc", split_k=2)),
        (64, 131072, 3072, GemvConfig(backend="tc", split_k=2)),
    ):
        q = _lm_query(max_rows=rows, out_features=n, in_features=k)
        assert _assert_contract_invariants(q, SM121) == expected_cfg

    # _CUDA_MAX_GRID_Y * 16 = 1048560 boundary: non-DSMEM split-K uses grid.y = ceil(N / 16).
    q_max_ok = _lm_query(max_rows=16, out_features=1048560, in_features=3072)
    assert _assert_contract_invariants(q_max_ok, SM121) == GemvConfig(
        backend="tc", split_k=2
    )
    q_max_ok_64 = _lm_query(max_rows=64, out_features=1048560, in_features=3072)
    assert _assert_contract_invariants(q_max_ok_64, SM121) == GemvConfig(
        backend="tc", split_k=2
    )
    for bad_n in (1048561, 1048576):
        q16_over = _lm_query(max_rows=16, out_features=bad_n, in_features=3072)
        assert _assert_contract_invariants(q16_over, SM121) == GemvConfig(
            backend="torch"
        )
        q64_over = _lm_query(max_rows=64, out_features=bad_n, in_features=3072)
        assert _assert_contract_invariants(q64_over, SM121) == GemvConfig(
            backend="prefill", prefill_tile=(64, 64, 128, 4, 2)
        )

    # Boundary exclusions stay on torch (or pre-existing defaults).
    for overrides in (
        {"max_rows": 16, "out_features": 16384},
        {"max_rows": 16, "out_features": 32319},
        {"max_rows": 16, "in_features": 1024},
        {"max_rows": 16, "in_features": 6144},
        {"max_rows": 257},
        {"max_rows": 512},
        {"out_features": 512},
        {"in_features": 512},
        {"in_features": 1088},  # K % 128 != 0 with weight >= 32 MiB
        {"bias_dtype": "bfloat16"},
    ):
        q = _lm_query(**overrides)
        cfg = _assert_contract_invariants(q, SM121)
        assert cfg == GemvConfig(backend="torch")

    # SM120 and device=None defaults are unchanged.
    q_m128 = _lm_query(max_rows=128, out_features=151936, in_features=4096)
    assert _assert_contract_invariants(q_m128, SM120) == GemvConfig(backend="torch")
    assert _assert_contract_invariants(q_m128, None) == GemvConfig(backend="torch")

    q_m48 = _lm_query(max_rows=48, out_features=43136, in_features=5120)
    assert _assert_contract_invariants(q_m48, SM120) == GemvConfig(
        backend="prefill", prefill_tile=(48, 64, 128, 3, 2)
    )
    assert _assert_contract_invariants(q_m48, None) == GemvConfig(backend="torch")


@pytest.mark.parametrize(
    "rows,n,k,out_dtype,expected_tile",
    [
        (24, 32768, 1024, torch.bfloat16, (48, 64, 128, 3, 2)),
        (64, 32768, 3072, torch.bfloat16, (64, 64, 128, 4, 2)),
        (160, 32768, 2048, torch.bfloat16, (128, 64, 128, 4, 2)),
        (64, 32768, 2048, torch.float32, (64, 64, 128, 4, 2)),
        (96, 32768, 2048, torch.float32, (64, 64, 128, 4, 2)),
    ],
)
def test_sm121_wide_lm_head_default_cuda_graph_parity(
    rows: int,
    n: int,
    k: int,
    out_dtype: torch.dtype,
    expected_tile: tuple[int, int, int, int, int],
):
    device = require_b12x()
    if torch.cuda.get_device_capability(device) != (12, 1):
        pytest.skip("SM121 default-path GPU parity test")
    torch.manual_seed(8100 + rows + n + k)
    x = torch.randn(rows, k, device=device, dtype=torch.bfloat16) * 0.25
    w = torch.randn(n, k, device=device, dtype=torch.bfloat16) * 0.25
    out = torch.full((rows, n), float("nan"), device=device, dtype=out_dtype)
    query = bf16_gemv.query_from_call(x, w, out=out)
    plan = bf16_gemv.plan(query)

    with PreparationSession(device=device, autotune=False, compile_workers=2) as sess:
        sess.prepare(
            (
                plan.request(
                    name="lm_head",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(x, w, out=out)
                    ),
                ),
            )
        )
        cfg = plan.selection.config
        assert cfg == GemvConfig(backend="prefill", prefill_tile=expected_tile)
        sess.freeze()

        graph = torch.cuda.CUDAGraph()
        with kernel_resolution_guard("sm121 wide lm head capture"):
            with torch.cuda.graph(graph):
                bf16_gemv.mm(x, w, out=out, plan=plan)
            try:
                for _ in range(3):
                    x.normal_(std=0.25)
                    out.fill_(float("nan"))
                    graph.replay()
                    torch.cuda.synchronize()
                    assert torch.isfinite(out).all()
                    ref = (x.float() @ w.float().T).to(out_dtype)
                    if out_dtype == torch.bfloat16:
                        torch.testing.assert_close(out, ref, rtol=1e-2, atol=2e-2)
                    else:
                        torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-3)
            finally:
                graph.reset()


@pytest.mark.parametrize(
    "rows,n,k,out_dtype",
    [
        (12, 32320, 5120, torch.bfloat16),
        (48, 32320, 5120, torch.float32),
        (48, 43094, 5120, torch.bfloat16),
        (64, 32320, 4096, torch.float32),
        (12, 131072, 3072, torch.float32),
        (16, 131072, 3072, torch.bfloat16),
        (48, 131072, 3072, torch.float32),
        (64, 131072, 4096, torch.bfloat16),
    ],
)
def test_sm121_vocab_tc_split2_default_cuda_graph_parity(
    rows: int,
    n: int,
    k: int,
    out_dtype: torch.dtype,
):
    device = require_b12x()
    if torch.cuda.get_device_capability(device) != (12, 1):
        pytest.skip("SM121 vocab tc split_k=2 parity test")
    torch.manual_seed(12177 + rows * 31 + k)
    x = (
        torch.randn((rows, k), dtype=torch.bfloat16, device=device) * 0.25
    ).contiguous()
    w = (torch.randn((n, k), dtype=torch.bfloat16, device=device) * 0.05).contiguous()
    out = torch.full((rows, n), float("nan"), dtype=out_dtype, device=device)
    ref = torch.matmul(x.float(), w.float().T).to(out_dtype)
    q = bf16_gemv.query_from_call(x, w, out=out)
    plan = bf16_gemv.plan(q)
    with PreparationSession(device=device, autotune=False, compile_workers=2) as sess:
        sess.prepare(
            (
                plan.request(
                    name="vocab_tc_sk2",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(x, w, out=out)
                    ),
                ),
            )
        )
        assert plan.selection.config == GemvConfig(backend="tc", split_k=2)
        sess.freeze()
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph):
                bf16_gemv.mm(x, w, out=out, plan=plan)
            out.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize(device)
            assert torch.isfinite(out).all()
            torch.testing.assert_close(out.float(), ref.float(), rtol=2e-2, atol=5e-2)
        finally:
            graph.reset()
