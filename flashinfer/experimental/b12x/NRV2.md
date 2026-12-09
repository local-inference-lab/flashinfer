# Experimental PRQ (NRV1/NRV2/NRV3) and Q8_0 B12X Kernels

This module adds compact pseudorandom-quantized (PRQ: NRV1 1-bit, NRV2 2-bit, NRV3 3-bit) and Q8_0 dense/MoE decoding inside B12X matrix kernels on SM120/SM121 GPUs.

## Dense Linear Recipes

`b12x.gemm.blockscaled` supports the following compact dense recipes with BF16 activations (and NVFP4 activations for `nrv2` G128 prefill):

- `q8_0`: 8-bit group-32 signed integer weights with E4M3/BF16 scales via `Q8_0MultiRowTCGemv` (`K % 128 == 0`, `N % 8 == 0`).
- `nrv2`: 2-bit PRQ seeds with signed E4M3 scales at group sizes 16, 32, and 128 (`NRV2MultiRowTCGemv` for A16 decode and `DenseGemmKernel` for A4 G128 prefill; `K % 256 == 0`, `N % 8 == 0`).
- `nrv3`: 3-bit PRQ seeds with signed E4M3 scales at group sizes 16, 32, and 128 (`NRV3MultiRowTCGemv` for A16 decode; `K % 256 == 0`, `N % 8 == 0`).

## Routed ReLU2 MoE

`b12x.moe.fused_moe` supports `PackedSource(format="nrv1" | "nrv2", nrv2_group_size=...)` with `NRV1Weights` / `NRV2Weights`:

- **W1A16 (`nrv1`) and W2A16 (`nrv2`) decode/prefill**: Supports scale groups 16, 32, 64, and 128 (`H % 128 == 0`, `I % 128 == 0`). Uses split-schedule W4A16/W2A16/W1A16 kernels with single-pass FC2 + fused `reduce_direct_topk_sum` when `fc2.n_tiles * size_m * top_k >= num_sms * 16`, and `(64, 256)` tiles for G16/G32 prefill.
- **Explicit W2A4 (`nrv2`, G128)**: Enabled via `ActivationSpec(mode="a4", nonlinearity="relu2", io_dtype=torch.bfloat16, a16_max_tokens=...)`. Preparation retains row-major seed pairs (`int32[E, N, K/16]`) and signed scale bytes (`uint8[E, N, K/128]`) without materializing BF16 weights.
  - When `a16_max_tokens > 0`, token counts `<= a16_max_tokens` execute W2A16 directly on the row-major A4 planes (`nrv2_r128`) without duplicating weight storage, while larger token counts execute A4.
  - An explicit staged ReLU2 prefill path (`nvfp4_share_input=True`, `nvfp4_materialize_intermediate=True`, deterministic output, `M` from 8 to 131072, `H=1024`, `top_k` in `{9, 22}`, G128, unit globals) separates FC1+ReLU2+G16-quantize (Phase 1) from full-I FP32-accumulated FC2 + ordered top-k reduction (Phase 2).

## Focused Tests

Run the PRQ/Q8_0/W4A16 GPU suites with the B12X compatibility package on `PYTHONPATH`:

```bash
export PYTHONPATH="$PWD/flashinfer/experimental/b12x/_compat:${PYTHONPATH:-}"
python -m pytest -q \
  tests/experimental/b12x/gemm/test_prq_dense.py \
  tests/experimental/b12x/gemm/test_nrv2.py \
  tests/experimental/b12x/gemm/test_iq2_xs.py \
  tests/experimental/b12x/moe/test_w4a16_tile_selection.py \
  tests/experimental/b12x/moe/test_fused_moe_variant_selection.py \
  tests/experimental/b12x/moe/test_nrv1_prq.py \
  tests/experimental/b12x/moe/test_nrv2.py \
  tests/experimental/b12x/moe/test_nrv2_conversion.py \
  tests/experimental/b12x/moe/test_nrv2_hybrid.py \
  tests/experimental/b12x/moe/test_nrv2_source.py \
  tests/experimental/b12x/moe/test_nrv2_validation.py \
  tests/experimental/b12x/preparation/test_tuning_predicates.py
```
