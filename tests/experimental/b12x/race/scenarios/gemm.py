"""Dense GEMM race scenarios (b12x blockscaled and related engines)."""

from __future__ import annotations

import random

import torch

from ._base import Scenario, _frozen_session, _generator, _rows_for_waves


def dense_blockscaled_mxfp8(device, case) -> Scenario:
    """b12x blockscaled MXFP8 GEMM at a fixed plan mode (quantized or a16).

    Defaults: the KDA input projection of GLM-5.3 Flash at tensor parallel 4
    (4096 -> 6288), with rows for about three waves of 64x128 output tiles.
    """
    from b12x.gemm import blockscaled
    from b12x.gemm.blockscaled._a16 import _weight_parts
    from b12x.preparation import PreparedCall

    n, k = case.get("n", 6288), case.get("k", 4096)
    mode = case.get("mode", "quantized")
    rows = case.get("rows") or _rows_for_waves(device, n, case.get("waves", 3))
    gen = _generator(case)
    weight = (torch.randn((n, k), generator=gen) * 64).clamp(-448, 448)
    weight = weight.to(device).to(torch.float8_e4m3fn)
    scales = torch.randint(122, 127, (n, k // 32), generator=gen, dtype=torch.int32)
    packed = blockscaled.pack_weight(weight, scales.to(torch.uint8).to(device))
    source = (torch.randn((rows, k), generator=gen) * 0.5).to(torch.bfloat16).to(device)
    out = torch.empty((rows, n), dtype=torch.bfloat16, device=device)

    query = blockscaled.query_from_call(source, packed, activation_mode=mode, out=out)
    plan = blockscaled.plan(query)
    values, scale_parts, gain, _ = _weight_parts(packed)

    def call(state):
        return PreparedCall(
            run=lambda: state.run(source, values, scale_parts, gain, out=out)
        )

    with _frozen_session(
        device, plan.request(name="race.dense_mxfp8", prepare_call=call)
    ) as (session, release):

        def forward():
            blockscaled.mm(source, packed, out, plan=plan)

        return Scenario(
            forward=forward,
            outputs={"out": out},
            reset=lambda: out.fill_(float("nan")),
            close=release(),
            keepalive=[session, plan, packed, source],
            description=f"dense MXFP8 {mode} {rows}x{k}->{n}",
        )


FAMILIES = {
    "dense_blockscaled_mxfp8": dense_blockscaled_mxfp8,
}

CASES = {
    "dense_blockscaled_mxfp8": [
        # GLM-5.3 Flash TP4 KDA input/output and MLA qkv_a projections.
        {"n": 6288, "k": 4096, "mode": "quantized"},
        {"n": 4096, "k": 2048, "mode": "quantized"},
        {"n": 2208, "k": 4096, "mode": "quantized"},
        {"rows": 96, "n": 6288, "k": 4096, "mode": "quantized"},
        {"n": 4096, "k": 1536, "mode": "a16"},
        {"rows": 16, "n": 4096, "k": 1536, "mode": "a16"},
    ],
}


def _fuzz_dense_blockscaled_mxfp8(rng: random.Random) -> dict:
    return {
        "rows": rng.choice((17, 32, 64, 96, 128, 200, 256, 512, None)),
        "n": 128 * rng.randint(4, 64),
        "k": 128 * rng.randint(4, 40),
        "mode": rng.choice(("quantized", "a16")),
        "seed": rng.getrandbits(31),
    }


FUZZ = {
    "dense_blockscaled_mxfp8": _fuzz_dense_blockscaled_mxfp8,
}


# Known races that mutations.py reintroduces; each must make a scenario fail.
MUTATIONS = {
    # Without fence.proxy.async between consumer generic-proxy reads and the
    # producer's TMA refill, a stage refill can land while consumers still read
    # it with ldmatrix (both PipelineTmaAsync.consumer_release in
    # b12x._lib.pipeline and the producer path in b12x._lib.dense_gemm.kernel
    # emit this fence; producer fence added in local-inference-lab/flashinfer#16).
    "dense_gemm_stage_fence": {
        "edits": [
            (
                "b12x._lib.pipeline",
                [
                    (
                        "cute.arch.fence_view_async_shared(loc=loc, ip=ip)\nif_generate(",
                        "if_generate(",
                    )
                ],
            ),
            (
                "b12x._lib.dense_gemm.kernel",
                [("cute.arch.fence_view_async_shared()", "pass")],
            ),
        ],
        "family": "dense_blockscaled_mxfp8",
        "cases": [
            {"rows": 512, "n": 6288, "k": 4096, "mode": "quantized"},
            {"n": 6288, "k": 4096, "mode": "quantized"},
        ],
        "delay": False,
    },
}
