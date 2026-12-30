"""Compile-job deduplication and capacity-enforcement tests for fused quantization preparers."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from b12x.preparation import DeviceIdentity, PreparationSession, PreparedCall
from b12x.quantization.mxfp8._fused_act_prep import (
    FusedActCaps as Mxfp8FusedActCaps,
    PreparedFusedActMxfp8,
    plan_fused_act as plan_mxfp8_fused_act,
    run_fused_act as run_mxfp8_fused_act,
)
from b12x.quantization.nvfp4._fused_act_prep import (
    FusedActCaps as Nvfp4FusedActCaps,
    PreparedFusedActNvfp4,
    plan_fused_act as plan_nvfp4_fused_act,
    run_fused_act as run_nvfp4_fused_act,
)
from b12x.quantization.nvfp4._fused_gated_rmsnorm_prep import (
    FusedGatedRmsNormCaps,
    PreparedFusedGatedRmsNormNvfp4,
    plan_fused_gated_rmsnorm,
    run_fused_gated_rmsnorm,
)

from ..conftest import require_b12x

SM121_48 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")


def test_fused_act_mxfp8_compile_jobs_deduplicate_across_max_m() -> None:
    detected = SimpleNamespace(ordinal=0, identity=SM121_48)
    jobs_on = set()
    jobs_off = set()
    plans = []
    for max_m in (1, 4, 16, 64, 256, 1024):
        p_on = plan_mxfp8_fused_act(
            Mxfp8FusedActCaps(
                device="cuda:0", max_m=max_m, intermediate_size=1024, use_pdl=True
            )
        )
        plans.append((max_m, p_on))
        jobs_on.add(
            p_on._compile_jobs(
                p_on.contract.default_config(p_on.query, SM121_48), detected
            )
        )
        p_off = plan_mxfp8_fused_act(
            Mxfp8FusedActCaps(
                device="cuda:0", max_m=max_m, intermediate_size=1024, use_pdl=False
            )
        )
        jobs_off.add(
            p_off._compile_jobs(
                p_off.contract.default_config(p_off.query, SM121_48), detected
            )
        )

    assert len(jobs_on) == 1
    assert len(jobs_off) == 1
    assert jobs_on != jobs_off
    for max_m, p in plans:
        assert p.query.max_m == max_m

    prepared = PreparedFusedActMxfp8(
        query=plans[1][1].query,  # max_m=4
        device=torch.device("cpu"),
        bundle=SimpleNamespace(),
    )
    with pytest.raises(ValueError, match="max_m=4"):
        prepared.run(
            torch.zeros((8, 2048), dtype=torch.bfloat16),
            torch.zeros((8, 1024), dtype=torch.float8_e4m3fn),
            torch.zeros((128, 32), dtype=torch.uint8),
        )


def test_fused_act_nvfp4_compile_jobs_deduplicate_across_max_m() -> None:
    detected = SimpleNamespace(ordinal=0, identity=SM121_48)
    jobs_on = set()
    jobs_off = set()
    plans = []
    for max_m in (1, 4, 16, 64, 256, 1024):
        p_on = plan_nvfp4_fused_act(
            Nvfp4FusedActCaps(
                device="cuda:0", max_m=max_m, intermediate_size=1024, use_pdl=True
            )
        )
        plans.append((max_m, p_on))
        jobs_on.add(
            p_on._compile_jobs(
                p_on.contract.default_config(p_on.query, SM121_48), detected
            )
        )
        p_off = plan_nvfp4_fused_act(
            Nvfp4FusedActCaps(
                device="cuda:0", max_m=max_m, intermediate_size=1024, use_pdl=False
            )
        )
        jobs_off.add(
            p_off._compile_jobs(
                p_off.contract.default_config(p_off.query, SM121_48), detected
            )
        )

    assert len(jobs_on) == 1
    assert len(jobs_off) == 1
    assert jobs_on != jobs_off
    for max_m, p in plans:
        assert p.query.max_m == max_m

    prepared = PreparedFusedActNvfp4(
        query=plans[1][1].query,  # max_m=4
        device=torch.device("cpu"),
        bundle=SimpleNamespace(),
    )
    with pytest.raises(ValueError, match="max_m=4"):
        prepared.run(
            torch.zeros((8, 2048), dtype=torch.bfloat16),
            torch.zeros((8, 512), dtype=torch.uint8),
            torch.zeros((128, 64), dtype=torch.uint8),
        )


def test_fused_gated_rmsnorm_nvfp4_compile_jobs_deduplicate_across_max_m(
    monkeypatch,
) -> None:
    import b12x._lib.utils.pdl as pdl_utils

    monkeypatch.setattr(pdl_utils, "get_sm_version", lambda _dev=None: 121)
    detected = SimpleNamespace(ordinal=0, identity=SM121_48)
    jobs_on = set()
    jobs_off = set()
    plans = []
    for max_m in (1, 4, 16, 64, 256, 1024):
        p_on = plan_fused_gated_rmsnorm(
            FusedGatedRmsNormCaps(
                device="cuda:0",
                max_m=max_m,
                num_heads=8,
                head_dim=128,
                use_pdl=True,
            )
        )
        plans.append((max_m, p_on))
        jobs_on.add(
            p_on._compile_jobs(
                p_on.contract.default_config(p_on.query, SM121_48), detected
            )
        )
        p_off = plan_fused_gated_rmsnorm(
            FusedGatedRmsNormCaps(
                device="cuda:0",
                max_m=max_m,
                num_heads=8,
                head_dim=128,
                use_pdl=False,
            )
        )
        jobs_off.add(
            p_off._compile_jobs(
                p_off.contract.default_config(p_off.query, SM121_48), detected
            )
        )

    assert len(jobs_on) == 1
    assert len(jobs_off) == 1
    assert jobs_on != jobs_off
    for max_m, p in plans:
        assert p.query.max_m == max_m

    prepared = PreparedFusedGatedRmsNormNvfp4(
        query=plans[1][1].query,  # max_m=4
        device=torch.device("cpu"),
        bundle=SimpleNamespace(),
    )
    with pytest.raises(ValueError, match="max_m=4"):
        prepared.run(
            torch.zeros((8, 8, 128), dtype=torch.bfloat16),
            torch.zeros((8, 8, 128), dtype=torch.bfloat16),
            torch.ones((128,), dtype=torch.bfloat16),
            torch.zeros((8, 512), dtype=torch.uint8),
            torch.zeros((128, 64), dtype=torch.uint8),
        )


def test_fused_quant_shared_bundles_multi_bucket_cuda_parity() -> None:
    device = require_b12x()
    torch.manual_seed(99)

    p_mx_4 = plan_mxfp8_fused_act(
        Mxfp8FusedActCaps(device=device, max_m=4, intermediate_size=512)
    )
    p_mx_16 = plan_mxfp8_fused_act(
        Mxfp8FusedActCaps(device=device, max_m=16, intermediate_size=512)
    )
    p_fp4_4 = plan_nvfp4_fused_act(
        Nvfp4FusedActCaps(device=device, max_m=4, intermediate_size=512)
    )
    p_fp4_16 = plan_nvfp4_fused_act(
        Nvfp4FusedActCaps(device=device, max_m=16, intermediate_size=512)
    )
    p_gr_4 = plan_fused_gated_rmsnorm(
        FusedGatedRmsNormCaps(device=device, max_m=4, num_heads=4, head_dim=128)
    )
    p_gr_16 = plan_fused_gated_rmsnorm(
        FusedGatedRmsNormCaps(device=device, max_m=16, num_heads=4, head_dim=128)
    )

    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        session.prepare(
            (
                p_mx_4.request(
                    name="mx_4", prepare_call=lambda s: PreparedCall(run=lambda: None)
                ),
                p_mx_16.request(
                    name="mx_16", prepare_call=lambda s: PreparedCall(run=lambda: None)
                ),
                p_fp4_4.request(
                    name="fp4_4", prepare_call=lambda s: PreparedCall(run=lambda: None)
                ),
                p_fp4_16.request(
                    name="fp4_16", prepare_call=lambda s: PreparedCall(run=lambda: None)
                ),
                p_gr_4.request(
                    name="gr_4", prepare_call=lambda s: PreparedCall(run=lambda: None)
                ),
                p_gr_16.request(
                    name="gr_16", prepare_call=lambda s: PreparedCall(run=lambda: None)
                ),
            )
        )

        # 1. mxfp8 fused_act
        x_16 = torch.randn((16, 1024), device=device, dtype=torch.bfloat16)
        q4 = torch.full((4, 512), 0xA5, device=device, dtype=torch.uint8).view(
            torch.float8_e4m3fn
        )
        q16 = torch.full((16, 512), 0x5A, device=device, dtype=torch.uint8).view(
            torch.float8_e4m3fn
        )
        s4 = torch.full((128, 16), 0xA5, device=device, dtype=torch.uint8)
        s16 = torch.full((128, 16), 0x5A, device=device, dtype=torch.uint8)
        run_mxfp8_fused_act(
            plan=p_mx_4, x=x_16[:4].contiguous(), q_out=q4, scale_out=s4
        )
        run_mxfp8_fused_act(plan=p_mx_16, x=x_16, q_out=q16, scale_out=s16)
        torch.cuda.synchronize()
        assert torch.equal(q4.view(torch.uint8), q16[:4].view(torch.uint8))
        with pytest.raises(ValueError, match="max_m=4"):
            run_mxfp8_fused_act(
                plan=p_mx_4, x=x_16[:8].contiguous(), q_out=q16[:8], scale_out=s16
            )

        # 2. nvfp4 fused_act
        gs = torch.ones((1,), device=device, dtype=torch.float32)
        fp4_4 = torch.full((4, 256), 0xA5, device=device, dtype=torch.uint8)
        fp4_16 = torch.full((16, 256), 0x5A, device=device, dtype=torch.uint8)
        sf4 = torch.full((128, 32), 0xA5, device=device, dtype=torch.uint8)
        sf16 = torch.full((128, 32), 0x5A, device=device, dtype=torch.uint8)
        run_nvfp4_fused_act(
            plan=p_fp4_4,
            x=x_16[:4].contiguous(),
            fp4_out=fp4_4,
            scale_out=sf4,
            global_scale=gs,
        )
        run_nvfp4_fused_act(
            plan=p_fp4_16, x=x_16, fp4_out=fp4_16, scale_out=sf16, global_scale=gs
        )
        torch.cuda.synchronize()
        assert torch.equal(fp4_4, fp4_16[:4])
        with pytest.raises(ValueError, match="max_m=4"):
            run_nvfp4_fused_act(
                plan=p_fp4_4,
                x=x_16[:8].contiguous(),
                fp4_out=fp4_16[:8],
                scale_out=sf16,
                global_scale=gs,
            )

        # 3. nvfp4 fused_gated_rmsnorm
        hid = torch.randn((16, 4, 128), device=device, dtype=torch.bfloat16)
        gate = torch.randn((16, 4, 128), device=device, dtype=torch.bfloat16)
        w = torch.ones((128,), device=device, dtype=torch.bfloat16)
        go4 = torch.full((4, 256), 0xA5, device=device, dtype=torch.uint8)
        go16 = torch.full((16, 256), 0x5A, device=device, dtype=torch.uint8)
        gsf4 = torch.full((128, 32), 0xA5, device=device, dtype=torch.uint8)
        gsf16 = torch.full((128, 32), 0x5A, device=device, dtype=torch.uint8)
        run_fused_gated_rmsnorm(
            plan=p_gr_4,
            hidden=hid[:4].contiguous(),
            gate=gate[:4].contiguous(),
            weight=w,
            fp4_out=go4,
            scale_out=gsf4,
            global_scale=gs,
        )
        run_fused_gated_rmsnorm(
            plan=p_gr_16,
            hidden=hid,
            gate=gate,
            weight=w,
            fp4_out=go16,
            scale_out=gsf16,
            global_scale=gs,
        )
        torch.cuda.synchronize()
        assert torch.equal(go4, go16[:4])
        with pytest.raises(ValueError, match="max_m=4"):
            run_fused_gated_rmsnorm(
                plan=p_gr_4,
                hidden=hid[:8].contiguous(),
                gate=gate[:8].contiguous(),
                weight=w,
                fp4_out=go16[:8],
                scale_out=gsf16,
                global_scale=gs,
            )
