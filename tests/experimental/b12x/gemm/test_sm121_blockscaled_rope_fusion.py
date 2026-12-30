"""Tests for SM121 MXFP8 Q-RoPE-eligible TMA-A16 suppression in blockscaled tuning."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from b12x.gemm.blockscaled._tuning import BlockscaledQuery, TUNING
from b12x.preparation import DeviceIdentity


SM120 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell")
SM121_48 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
SM121_44 = DeviceIdentity("nvidia", (12, 1), 44, "NVIDIA GB10")
SM121_40 = DeviceIdentity("nvidia", (12, 1), 40, "NVIDIA GB10")
SM103 = DeviceIdentity("nvidia", (10, 3), 148, "NVIDIA B300")


def _mxfp8_query(
    m: int,
    n: int,
    k: int,
    *,
    activation_mode: str = "auto",
    source_activation: str = "identity",
    autotune_effort: str = "default",
) -> BlockscaledQuery:
    pad_k = ((k + 127) // 128) * 128
    return BlockscaledQuery(
        recipe="mxfp8",
        num_tokens=m,
        in_features=k,
        padded_in_features=pad_k,
        out_features=n,
        activation_mode=activation_mode,
        source_activation=source_activation,
        source_contiguous=True,
        autotune_effort=autotune_effort,
    )


def _a16_auto_choices(query: BlockscaledQuery, device: DeviceIdentity | None):
    return [
        cfg
        for _, cfg in TUNING.choices(query, device)
        if cfg.mode == "a16" and cfg.a16_backend == "auto"
    ]


def test_sm121_prunes_tma_a16_on_qrope_eligible_mxfp8_decode_shapes_cpu() -> None:
    """SM121 suppresses TMA-A16 under default effort on Q-RoPE-eligible MXFP8 decode shapes."""
    assert TUNING.candidate_contract_version == 91

    # Previously leaked SM121 geometries: K=1024 with 3072 <= N < 16384 (M <= 16),
    # K in {1024, 1280, 1536} with N >= 16384 (M=9..16), and N > 32768 (M <= 16).
    qrope_shapes = (
        (1, 3072, 1024),
        (1, 4096, 1024),
        (8, 4096, 1024),
        (16, 4096, 1024),
        (1, 12288, 1024),
        (16, 12288, 1024),
        (16, 24576, 1024),
        (16, 24576, 1280),
        (9, 24576, 1536),
        (16, 24576, 1536),
        (9, 32768, 1536),
        (16, 32768, 1536),
        (16, 49152, 1536),
    )

    for dev in (SM120, SM121_48, SM121_44, SM121_40):
        for m, n, k in qrope_shapes:
            for activation_mode in ("auto", "a16"):
                q = _mxfp8_query(m, n, k, activation_mode=activation_mode)
                assert _a16_auto_choices(q, dev) == [], (dev, m, n, k, activation_mode)

                default_cfg = TUNING.default_config(q, dev)
                TUNING.validate_config(q, default_cfg, dev)
                assert default_cfg.mode == "a16"
                assert default_cfg.a16_backend == "tc_gemv"

                default_choices = {cfg for _, cfg in TUNING.choices(q, dev)}
                assert default_cfg in default_choices

                off_choices = {
                    cfg
                    for _, cfg in TUNING.choices(replace(q, autotune_effort="off"), dev)
                }
                assert off_choices == {default_cfg}

                # Audit effort lifts the efficiency predicate and still exposes TMA-A16.
                audit_auto = _a16_auto_choices(replace(q, autotune_effort="audit"), dev)
                assert len(audit_auto) > 0


def test_sm121_retains_tma_a16_on_non_qrope_boundary_shapes_cpu() -> None:
    """Shapes outside the Q-RoPE predicate keep TMA-A16 selectable on SM121."""
    # K < 1024 (e.g. TP4 shared down-projection K=576/640 N=5120),
    # N < 3072 with K=1024, M > 16 with N >= 16384, and SwiGLU activation
    # are outside the Q-RoPE suppression window.
    non_qrope_shapes = (
        (8, 5120, 576, "identity"),
        (8, 5120, 640, "identity"),
        (8, 2048, 1024, "identity"),
        (17, 24576, 1536, "identity"),
        (16, 4096, 1024, "swiglu_bf16"),
    )
    for m, n, k, act in non_qrope_shapes:
        q = _mxfp8_query(m, n, k, source_activation=act)
        assert len(_a16_auto_choices(q, SM121_48)) > 0, (m, n, k, act)
        assert len(_a16_auto_choices(q, SM120)) > 0, (m, n, k, act)

    # Non-SM12x targets (SM103 and device=None) are unaffected.
    q_edge = _mxfp8_query(16, 4096, 1024, activation_mode="a16")
    assert TUNING.default_config(q_edge, SM103).a16_backend == "auto"
    assert TUNING.default_config(q_edge, None).a16_backend == "auto"


@pytest.mark.parametrize(
    "m,n,k,activation_mode",
    [
        (16, 4096, 1024, "auto"),
        (16, 24576, 1536, "a16"),
    ],
)
def test_sm121_default_autotune_preserves_qrope_fusion_gpu(
    m: int,
    n: int,
    k: int,
    activation_mode: str,
) -> None:
    """Default-effort autotune on SM121 never picks TMA-A16 and keeps Q-RoPE fusion working."""
    from b12x.gemm import blockscaled
    from b12x.gemm.blockscaled._a16 import _weight_parts
    from b12x.preparation import PreparationSession, PreparedCall, autotune_effort
    from b12x.testing.reference.helpers import require_b12x

    from .test_blockscaled_a16 import assert_close, make_weight

    device = require_b12x()
    if torch.cuda.get_device_capability(device) != (12, 1):
        pytest.skip("SM121-only Q-RoPE fusion autotune test")

    torch.manual_seed(9840 + m * 17 + n + k)
    weight, decoded, _ = make_weight("mxfp8", n, k)
    source = torch.randn((m, k), device=device, dtype=torch.bfloat16) * 0.25
    out = torch.full((m, n), float("nan"), device=device, dtype=torch.bfloat16)
    workspace = torch.empty(16 * 1024 * 1024, dtype=torch.uint8, device=device)
    values, scales, gain, _ = _weight_parts(weight)

    def _make_call(st):
        return PreparedCall(
            run=lambda: st.run(
                source,
                values,
                scales,
                gain,
                out=out,
                workspace=workspace,
            ),
            output=out,
            produce=lambda: None,
        )

    with PreparationSession(device=device, autotune=True) as session:
        with autotune_effort("default"):
            decl = blockscaled.plan(
                blockscaled.query_from_call(
                    source,
                    weight,
                    activation_mode=activation_mode,
                    out=out,
                    workspace=workspace,
                )
            )
        session.prepare(
            (
                decl.request(
                    name=f"sm121_qrope_fusion_{m}_{n}_{k}_{activation_mode}",
                    prepare_call=_make_call,
                    benchmark_call=_make_call,
                ),
            )
        )
        cfg = decl.selection.config
        assert cfg.mode == "a16"
        assert cfg.a16_backend == "tc_gemv"

        rope_runner = blockscaled.prepare_tc_gemv_rope(decl, head_dim=128, rope_dim=64)
        assert rope_runner is not None
        flags = blockscaled.allocate_persistent_flags(decl)
        if flags is not None:
            rope_runner = blockscaled.prepare_tc_gemv_rope(
                decl, head_dim=128, rope_dim=64, flags=flags
            )
            assert rope_runner is not None
        session.freeze()

        angles = torch.randn((m, 32), dtype=torch.float32, device=device) * 0.5
        cs = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1).contiguous()
        vals_u8 = weight.weight.values.view(torch.uint8)
        scales_u8 = weight.weight.scale_mma.view(torch.uint8)

        def _rope_ref(src: torch.Tensor) -> torch.Tensor:
            raw_ref = (src.float() @ decoded.T).view(m, n // 128, 128)
            nope = raw_ref[..., :64]
            r_ev = raw_ref[..., 64::2]
            r_od = raw_ref[..., 65::2]
            c_v = cs[:, None, :32]
            s_v = cs[:, None, 32:]
            rot = torch.empty_like(raw_ref[..., 64:])
            rot[..., 0::2] = r_ev * c_v - r_od * s_v
            rot[..., 1::2] = r_od * c_v + r_ev * s_v
            return torch.cat([nope, rot], dim=-1).view(m, n)

        out.fill_(float("nan"))
        blockscaled.run_tc_gemv_rope(
            rope_runner, source, vals_u8, scales_u8, out, cs, workspace
        )
        torch.cuda.synchronize(device)
        assert torch.isfinite(out).all()
        assert_close(out, _rope_ref(source))

        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph):
                blockscaled.run_tc_gemv_rope(
                    rope_runner, source, vals_u8, scales_u8, out, cs, workspace
                )
            source.neg_()
            out.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize(device)
            assert torch.isfinite(out).all()
            assert_close(out, _rope_ref(source))
        finally:
            graph.reset()
