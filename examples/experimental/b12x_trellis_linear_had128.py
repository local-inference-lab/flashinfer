# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Run one dense EXL3 trellis_linear layer with the in-tree Hadamard-128
# transform supplied explicitly, and compare it with a PyTorch reference. The
# example prepares the pre/post Hadamard launchers with the layer plan, so it
# also runs under a frozen/resolution-guarded session and CUDA graph replay.
# Needs an SM120 or SM121 GPU. From the repository root:
#
#   PYTHONPATH="$PWD:$PWD/flashinfer/experimental/b12x/_compat" \
#     python examples/experimental/b12x_trellis_linear_had128.py

from __future__ import annotations

import sys

import torch


def _hadamard_128(device: torch.device) -> torch.Tensor:
    h = torch.ones((1, 1), dtype=torch.float64)
    while h.shape[0] < 128:
        h = torch.cat((torch.cat((h, h), dim=1), torch.cat((h, -h), dim=1)), dim=0)
    return (h / (128.0**0.5)).to(device=device, dtype=torch.float32)


def main() -> None:
    if not torch.cuda.is_available():
        sys.exit("No CUDA device: this example needs an SM120 or SM121 GPU.")
    major, minor = torch.cuda.get_device_capability()
    if (major, minor) not in ((12, 0), (12, 1)):
        sys.exit(f"b12x needs an SM120 or SM121 GPU; found sm_{major}{minor}.")

    try:
        from b12x._lib.runtime_control import kernel_resolution_guard
        from b12x.gemm import trellis_linear
        from b12x.moe._shared.kernels.w4a16.kernel.hadamard128 import (
            make_in_tree_hadamard_128,
        )
        from b12x.preparation import PreparationSession, PreparedCall
        from b12x.preparation.types import require_prepared
        from b12x.testing.reference.trellis_moe import build_trellis_weight
    except ImportError as error:
        sys.exit(
            f"b12x with trellis_linear is not importable ({error}); see the header."
        )

    device = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device="cpu").manual_seed(2026)
    m, k, n, bits = 16, 1024, 512, 4
    payload, weights = build_trellis_weight(
        gen,
        experts=1,
        out_features=n,
        in_features=k,
        bits=bits,
        device=device,
        codebook="lut_e4m3",
    )
    suh = torch.ones(k, dtype=torch.float16, device=device)
    svh = torch.ones(n, dtype=torch.float16, device=device)
    weight = trellis_linear.prepare_weight(
        payload[0], suh, svh, codebook="lut_e4m3", params_dtype=torch.float16
    )
    x = (torch.randn((m, k), generator=gen) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )
    out = torch.empty((m, n), dtype=torch.bfloat16, device=device)
    rotated_f16 = torch.empty((m, k), dtype=torch.float16, device=device)
    gemm_output = torch.empty((m, n), dtype=torch.float16, device=device)

    had = make_in_tree_hadamard_128()
    query = trellis_linear.query_from_weight(
        weight,
        max_rows=m,
        input_dtype=torch.bfloat16,
        output_mode="provided",
        c_tmp_mode="internal",
        hadamard_128=had,
        gemm_output_provided=True,
        rotated_f16_provided=True,
    )
    plan = trellis_linear.plan(query, weight=weight, hadamard_128=had)

    def make_call(state):
        return PreparedCall(
            run=lambda: state.run(
                x,
                output=out,
                gemm_output=gemm_output,
                rotated_f16=rotated_f16,
            ),
            produce=lambda: None,
        )

    with PreparationSession(device=device, autotune=False, compile_workers=1) as sess:
        sess.prepare(
            (
                plan.request(
                    name="example_trellis_linear_had128", prepare_call=make_call
                ),
            )
        )
        state = require_prepared(plan, "gemm.trellis_linear", device)
        with kernel_resolution_guard("example supplied in-tree Hadamard-128"):
            state.run(
                x,
                output=out,
                gemm_output=gemm_output,
                rotated_f16=rotated_f16,
            )
            torch.cuda.synchronize(device)
            eager = out.clone()
            graph = torch.cuda.CUDAGraph()
            out.fill_(float("nan"))
            with torch.cuda.graph(graph):
                state.run(
                    x,
                    output=out,
                    gemm_output=gemm_output,
                    rotated_f16=rotated_f16,
                )
            graph.replay()
            torch.cuda.synchronize(device)
            assert torch.isfinite(out).all()
            assert torch.equal(out, eager)

    # Independent reference: trellis_linear applies the block Hadamard on both
    # sides of the decoded weights, with suh/svh pre/post scales.
    h128 = _hadamard_128(device)
    q_kn = weights[0].transpose(0, 1).contiguous()
    w_kn = (q_kn.reshape(k, n // 128, 128) @ h128).reshape(k, n)
    w_kn = w_kn * svh.to(torch.float32).unsqueeze(0)
    w_nk = (w_kn.transpose(0, 1).contiguous().reshape(n, k // 128, 128) @ h128).reshape(
        n, k
    )
    w_nk = w_nk * suh.to(torch.float32).unsqueeze(0)
    reference = (x.float() @ w_nk.transpose(0, 1)).to(torch.bfloat16)
    relative = (out.float() - reference.float()).norm() / reference.float().norm()

    print(
        f"trellis_linear M={m} K={k} N={n} bits={bits}: "
        f"relative L2 error {float(relative):.5f}"
    )
    if float(relative) >= 2e-2:
        sys.exit(f"reference mismatch: relative L2 {float(relative):.5f}")


if __name__ == "__main__":
    main()
