# `b12x` Paged NVFP4 (`nvfp4_4o6k`) KV Cache Layout Contract (SM120 / SM121)

This note specifies the physical storage layout, element quantization contract,
and kernel access invariants for `b12x`'s `nvfp4_4o6k` paged KV format across
`b12x.attention.paged_kv_write`, `b12x.attention.paged_decode`, and
`b12x.attention.paged_nvfp4`, and records how it intentionally differs from the
SM100/SM103 MSA paged NVFP4 layout
([`nvfp4_msa_paged_kv_layout.md`](./nvfp4_msa_paged_kv_layout.md)) and upstream
`NVFP44Over6Config`.

## 1. Fixed geometry

| Symbol | Value | Meaning |
|---|---|---|
| `D` | `128` | `head_dim_qk == head_dim_vo` (attention; `paged_kv_write` supports any multiple of 16) |
| `P` | `128` | tokens per page (`page_size`) |
| `G` | `16` | contiguous head-dim channels per E4M3 block scale |
| `DATA_DIM` | `D // 2 = 64` | packed E2M1 bytes per token per KV head |
| `SCALE_DIM` | `D // G = 8` | E4M3 block scale bytes per token per KV head |
| `Hkv` | runtime (`>= 1`) | KV heads per rank |

For `Hkv = 8, D = 128, P = 128` across 8 global KV layers:
- FP8 E4M3 baseline: `2 * 128 * 8 * 128 = 262,144 B/layer/page` (`2,097,152 B/page` across 8 layers; `16.00 GiB` / 1M tokens).
- `nvfp4_4o6k`: `2 * 128 * 8 * (64 + 8) = 147,456 B/layer/page` (`1,179,648 B/page` across 8 layers; `9.00 GiB` / 1M tokens, **-43.75%**).

## 2. Element encoding (`nvfp4_4o6k`)

- **Packed data (`k_cache`, `v_cache`):** `uint8`, two E2M1 elements per byte
  with the even channel in the low nibble (`byte = code[2i] | (code[2i+1] << 4)`).
  Code bits are `sign << 3 | mag` (`0, 0.5, 1, 1.5, 2, 3, 4, 6`).
- **Block scales (`k_scales`, `v_scales`):** one non-negative finite FP8 E4M3
  byte (`float8_e4m3fn` or `uint8` bit-pattern) per 16 contiguous channels of
  one token, stored **linearly (unswizzled)**.
- **Per-side quantization rule (no global tensor scale):**
  - **Keys (`K`):** 4-or-6 L1 MAE block selection (`4o6k`). Each thread owns one
    16-element block (`amax = max(|x|)`), evaluates both `s6 = e4m3(amax / 6)`
    and `s4 = e4m3(amax / 4)` in registers with zero warp shuffles and zero
    shared memory, and picks the scale minimizing `sum_i |x_i - dequant(q_i, s)|`.
  - **Values (`V`):** fixed `s6 = e4m3(amax / 6)` (avoids clipping large value
    outliers while keeping write cost minimal).
  - **No global scale tensor:** dequantization is directly
    `x = e2m1(q) * float(e4m3(sf))`, eliminating separate per-layer global scale
    calibration and keeping paged KV writes stateless per token.

## 3. Canonical 4-tensor token-major layout

`b12x` stores NVFP4 K/V data and scales in **four separate token-major tensors**
mirroring `b12x.attention.paged_decode`'s `[pages, page_size, Hkv, ...]` NHD
page pool layout:

| Tensor | Shape (row-major) | Dtype | Row byte width | Alignment (attention / writer) |
|---|---|---|---|---|
| `k_cache` | `[num_pages, 128, Hkv, 64]` | `uint8` | `64 B` | 16 B / 8 B |
| `v_cache` | `[num_pages, 128, Hkv, 64]` | `uint8` | `64 B` | 16 B / 8 B |
| `k_scales` | `[num_pages, 128, Hkv, 8]` | `uint8` / `float8_e4m3fn` | `8 B` | 8 B / 1 B |
| `v_scales` | `[num_pages, 128, Hkv, 8]` | `uint8` / `float8_e4m3fn` | `8 B` | 8 B / 1 B |

Standalone `paged_kv_write` emits 8-byte data stores (`st_global_v2_u32`) and
1-byte scale stores (`st_global_u8`), supporting any multiple-of-16 head dim;
`D=128` attention readers (`paged_decode`, `paged_nvfp4`) require 16 B data and
8 B scale alignment for vectorized `cp.async` / coalesced loads.

### 3.1 Op ownership in `b12x.attention`

- **KV write (`b12x.attention.paged_kv_write` and `paged_decode.write_kv`):**
  Shared `PagedKVWriteKernel` (`paged_decode/_kv_write.py`) specialized via
  `const_expr` across `"bfloat16"`, `"float8_e4m3fn"`, and `"nvfp4_4o6k"`.
  Standalone `paged_kv_write.run(..., k_scales=..., v_scales=...)` dispatches
  through companion `@torch.library.custom_op("b12x::paged_kv_write_scaled",
  mutates_args=("k_cache", "k_scales", "v_cache", "v_scales"))`, leaving the
  existing 2-tensor `b12x::paged_kv_write` schema untouched for BF16/FP8.
- **Decode / verify (`b12x.attention.paged_decode`):**
  Shared `PagedDecodeKernel` (`paged_decode/_kernel.py`) specialized via
  `const_expr` for `Caps(kv_dtype="nvfp4_4o6k", ...)` with optional
  `k_scales`/`v_scales` on `bind()` and `write_kv()`.
- **Chunked prefill (`b12x.attention.paged_nvfp4`):**
  Standalone `PagedNVFP4PrefillKernel` (4-producer/8-consumer FP8-MMA with
  producer-side register dequant into XOR-swizzled E4M3 SMEM).

### 3.2 Ingress and MMA implications on SM120 / SM121

- **Why `k_scales`/`v_scales` use `cp.async` instead of TMA:** Each token's scale
  row is `D // 16 = 8` bytes wide (`stride[2] = 8 B`), which violates TMA's
  16-byte global stride/alignment requirement. The decode/verify producer uses
  `cp.async` into linear shared memory with `ld_shared_u8_offset` reads (gated
  by `const_expr` in `PagedDecodeKernel`, while BF16/FP8 keep TMA); the prefill
  producer uses 2 lanes/row 128-byte coalesced global loads into register
  dequantization (`e2m1 * e4m3 -> e4m3`) followed by XOR-swizzled E4M3 SMEM
  staging for `ldmatrix` + `mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16`.
- **Dynamic range difference between decode and prefill:**
  - Decode/verify dequantizes to BF16 (`cvt.rn.bf16x2.e2m1x2` +
    `cvt.rn.bf16x2.e4m3x2` + `mul.bf16x2`) and executes BF16 MMA (exact up to
    `6 * 448 = 2688.0`).
  - Prefill/extend dequantizes to FP8 E4M3 (`|K|, |V|` saturate at `448.0`) and
    executes full-rate SM120 FP8-MMA with overflow-safe scaling (`Q_FP8_MAX=1.0`,
    `P_FP8_SCALE=4.0`, bounding every intermediate below FP16 max `65,504`).

## 4. Intentional differences vs. SM100/SM103 MSA (`nvfp4_msa_paged_kv_layout.md`)

| Dimension | `b12x` `nvfp4_4o6k` (SM120/SM121) | `flashinfer.msa_ops` (SM100/SM103) |
|---|---|---|
| Storage topology | 4 separate token-major tensors `[pages, P, Hkv, ...]` | Single slab per page with head-major `[Hkv, P, ...]` regions |
| V-scale layout | Linear unswizzled `[pages, P, Hkv, 8]` | SM100 consumer swizzle `(t//4)*4 + s//2, (s%2)*4 + t%4` |
| Quantization rule | K: 4-or-6 MAE (`4o6k`), V: `max/6`; no global scales | Per-side `k_global_scale` / `v_global_scale`; `nvfp4` or `nvfp4_4over6` |
| Attention families | Dense/sliding-window causal GQA (`D=128, P=128`), sinks, relative bias | MiniMax Sparse Attention (`TOPK=16`, `Hkv <= 4`) |
| `b12x` integration | Shared `paged_kv_write` / `paged_decode` + standalone `paged_nvfp4` prefill | Dedicated MSA route & `page_layout()` |
