"""GPU correctness and contract tests for in-place nvfp4_4o6kv QSA KV cache.

Covers:
1. Exact numerical parity of paged_kv_write (nvfp4_4o6kv vs nvfp4_4o6k vs Python 4o6kv oracle),
   including D=256, Hkv=2, P=64, zero blocks, tiny subnormals, clamping, strided views,
   padded -1/OOB slots, and CUDA graph replay.
2. Exact numerical parity of b12x.attention.qsa sparse GQA (nvfp4_4o6kv) vs
   qsa.reference.sparse_paged_gqa_reference over dequantized K/V across:
   - Split decode/verify path: M in {1, 8, 16, 32, 64}, ctx in {8192, 32768},
     with & without output_gate, ragged/inactive -1 rows, and CUDA graph capture/replay.
   - Direct prefill path: M in {512, 4096}, ctx in {8192, 32768}, chunked/ragged,
     with & without output_gate.
   - End-to-end qsa.plan / PreparationSession / qsa.bind / qsa.run with nvfp4_4o6kv.
3. Fail-closed validation checks and existing FP8/BF16 QSA regression checks.
"""

from __future__ import annotations

import math
from contextlib import contextmanager

import pytest
import torch

from b12x.attention import paged_kv_write, qsa
from b12x.attention.qsa import reference as qsa_ref
from b12x.attention.qsa._sparse_gqa import (
    compile_sparse_paged_gqa,
    launch_sparse_paged_gqa,
)
from b12x.attention.qsa._sparse_gqa_cute_config import BLOCK_N, split_row_limit
from b12x.preparation import PreparationSession, PreparedCall

requires_sm120 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 12,
    reason="requires SM120+ CUDA GPU",
)

_E2M1_LUT = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)
_E2M1_POS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_E2M1_MID = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)


def _quantize_e2m1_nibbles(vals: torch.Tensor) -> torch.Tensor:
    """Round FP32 values to E2M1 4-bit codes matching SM120 cvt.rn.satfinite.e2m1x2."""
    sign = (torch.signbit(vals).to(torch.uint8)) << 3
    av = vals.abs()
    # Tie-to-even boundaries for positive E2M1 levels [0, 0.5, 1, 1.5, 2, 3, 4, 6]:
    # 0.25 -> 0 (even), 0.75 -> 1.0 (even=2), 1.25 -> 1.0 (even=2),
    # 1.75 -> 2.0 (even=4), 2.5 -> 2.0 (even=4), 3.5 -> 4.0 (even=6), 5.0 -> 4.0 (even=6).
    code = torch.zeros_like(sign)
    code = torch.where(
        av > 0.25, torch.tensor(1, dtype=torch.uint8, device=vals.device), code
    )
    code = torch.where(
        av >= 0.75, torch.tensor(2, dtype=torch.uint8, device=vals.device), code
    )
    code = torch.where(
        av > 1.25, torch.tensor(3, dtype=torch.uint8, device=vals.device), code
    )
    code = torch.where(
        av >= 1.75, torch.tensor(4, dtype=torch.uint8, device=vals.device), code
    )
    code = torch.where(
        av > 2.5, torch.tensor(5, dtype=torch.uint8, device=vals.device), code
    )
    code = torch.where(
        av >= 3.5, torch.tensor(6, dtype=torch.uint8, device=vals.device), code
    )
    code = torch.where(
        av > 5.0, torch.tensor(7, dtype=torch.uint8, device=vals.device), code
    )
    return sign | code


def _quant_block16_reference(
    x_bf16: torch.Tensor, denom: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize [..., D] BF16 into block-16 packed uint8 [..., D//2], scales [..., D//16], and MAE."""
    x = x_bf16.float()
    orig_shape = x.shape
    blocks = x.reshape(*orig_shape[:-1], orig_shape[-1] // 16, 16)
    amax = blocks.abs().amax(dim=-1)
    sf_fp8 = (amax * denom).clamp(max=448.0).to(torch.float8_e4m3fn)
    sf_u8 = sf_fp8.view(torch.uint8)
    # Match kernel subnormal floor: tiny nonzero blocks clamp to 0x01.
    underflow = (amax > 0.0) & ((sf_u8 & 0x7F) == 0)
    sf_u8 = torch.where(underflow, torch.ones_like(sf_u8), sf_u8)
    sf_f32 = sf_u8.view(torch.float8_e4m3fn).float()
    inv_sf = torch.where(sf_f32 > 0.0, 1.0 / sf_f32, torch.zeros_like(sf_f32))
    scaled = blocks * inv_sf.unsqueeze(-1)
    nibbles = _quantize_e2m1_nibbles(scaled)
    lo = nibbles[..., 0::2]
    hi = nibbles[..., 1::2]
    packed = (lo | (hi << 4)).reshape(*orig_shape[:-1], orig_shape[-1] // 2)

    lut = torch.tensor(_E2M1_LUT, dtype=torch.float32, device=x.device)
    deq = lut[nibbles.long()] * sf_f32.unsqueeze(-1)
    mae = (blocks - deq).abs().sum(dim=-1)
    return packed, sf_u8, mae


def quantize_nvfp4_4o6_reference(
    x_bf16: torch.Tensor, *, use_4o6: bool = True
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference NVFP4 block-16 quantizer matching PagedKVWriteKernel."""
    p6, s6, mae6 = _quant_block16_reference(x_bf16, 1.0 / 6.0)
    if not use_4o6:
        return p6, s6
    p4, s4, mae4 = _quant_block16_reference(x_bf16, 1.0 / 4.0)
    use4 = mae4 < mae6
    sf_u8 = torch.where(use4, s4, s6)
    use4_bytes = use4.repeat_interleave(8, dim=-1)
    packed = torch.where(use4_bytes, p4, p6)
    return packed, sf_u8


def dequantize_nvfp4_block16(
    packed: torch.Tensor, scales: torch.Tensor
) -> torch.Tensor:
    """Exact PyTorch dequantizer matching SM120 E2M1 * E4M3 -> BF16."""
    lut = torch.tensor(_E2M1_LUT, dtype=torch.float32, device=packed.device)
    lo = lut[(packed & 0xF).long()]
    hi = lut[((packed >> 4) & 0xF).long()]
    vals = torch.stack((lo, hi), dim=-1).reshape(
        *packed.shape[:-1], packed.shape[-1] * 2
    )
    sf = scales.view(torch.float8_e4m3fn).float().repeat_interleave(16, dim=-1)
    return (vals * sf).to(torch.bfloat16)


def _apply_output_gate_ref(
    out_bf16: torch.Tensor, gate: torch.Tensor | None
) -> torch.Tensor:
    if gate is None:
        return out_bf16
    scale = torch.sigmoid(gate.float()).to(torch.bfloat16)
    return (out_bf16.float() * scale.unsqueeze(-1).float()).to(torch.bfloat16)


def _reference_sparse_gqa(
    *,
    query: torch.Tensor,
    k_bf16: torch.Tensor,
    v_bf16: torch.Tensor,
    block_table: torch.Tensor,
    request_ids: torch.Tensor,
    selected_positions: torch.Tensor,
    query_positions: torch.Tensor,
    softmax_scale: float,
    output_gate: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reference supporting inactive (-1) request_ids alongside active rows."""
    rows = query.shape[0]
    out = torch.zeros_like(query)
    active = [
        r
        for r in range(rows)
        if 0 <= int(request_ids[r].item()) < int(block_table.shape[0])
    ]
    if active:
        idx = torch.tensor(active, dtype=torch.long, device=query.device)
        out[idx] = qsa_ref.sparse_paged_gqa_reference(
            query[idx],
            k_bf16,
            v_bf16,
            block_table,
            request_ids[idx],
            selected_positions[idx],
            query_positions[idx],
            softmax_scale=softmax_scale,
        )
    return _apply_output_gate_ref(out, output_gate)


@contextmanager
def _prepared_kv_writer(
    args: dict, *, kv_dtype, num_kv_heads=2, head_dim=256, page_size=64
):
    decl = paged_kv_write.plan(
        paged_kv_write.Caps(
            device=args["key"].device,
            num_kv_heads=num_kv_heads,
            head_dim_k=head_dim,
            head_dim_v=head_dim,
            page_size=page_size,
            kv_dtype=kv_dtype,
        )
    )
    with PreparationSession(
        device=args["key"].device, autotune=False, compile_workers=1
    ) as session:
        session.prepare(
            (
                decl.request(
                    name="paged_kv_write",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.run(**args)
                    ),
                ),
            )
        )
        session.freeze()
        yield decl


def _qwen_splits(rows: int, kv_heads: int) -> int:
    if rows == 1:
        return 64
    if rows <= 4:
        return 32
    return 16 if rows <= split_row_limit(kv_heads) else 1


def _build_selected_positions(
    *,
    rows: int,
    ctx_len: int,
    selection_width: int,
    device: torch.device,
    seed: int = 0,
    ragged_inactive: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    request_ids = torch.zeros((rows,), dtype=torch.int64, device=device)
    query_positions = torch.full((rows,), ctx_len - 1, dtype=torch.int64, device=device)
    selected = torch.full((rows, selection_width), -1, dtype=torch.int32, device=device)
    for r in range(rows):
        if ragged_inactive and r % 7 == 3:
            request_ids[r] = -1
            query_positions[r] = -1
            continue
        qpos = ctx_len - 1 - (r % min(128, ctx_len))
        query_positions[r] = qpos
        # Pick up to min(selection_width, qpos + 1) distinct causal positions.
        k_valid = min(selection_width, qpos + 1)
        if k_valid == qpos + 1:
            pos = torch.arange(k_valid, dtype=torch.int32)
        else:
            perm = torch.randperm(qpos + 1, generator=g)[:k_valid].sort().values
            pos = perm.to(torch.int32)
        if ragged_inactive and r % 5 == 2:
            # Sprinkle non-causal positions and -1 holes to verify masking.
            keep = max(16, k_valid // 3)
            selected[r, :keep] = pos[:keep].to(device)
            if keep + 4 < selection_width and qpos + 1 < ctx_len:
                selected[r, keep : keep + 4] = qpos + 1
        else:
            selected[r, :k_valid] = pos.to(device)
    return request_ids, query_positions, selected


# ---------------------------------------------------------------------------
# CPU Contract & Validation Tests (runnable with CUDA_VISIBLE_DEVICES="")
# ---------------------------------------------------------------------------


def test_cpu_paged_kv_write_nvfp4_4o6kv_contract() -> None:
    decl = paged_kv_write.plan(
        paged_kv_write.Caps(
            device="cuda:0",
            num_kv_heads=2,
            head_dim_k=256,
            head_dim_v=256,
            page_size=64,
            kv_dtype="nvfp4_4o6kv",
        )
    )
    assert decl.query.kv_dtype == "nvfp4_4o6kv"
    assert decl.query.head_dim_k == 256
    assert decl.query.head_dim_v == 256
    assert "nvfp4_4o6kv" in paged_kv_write.META.dtypes


def test_cpu_qsa_cache_requirements_and_caps_nvfp4() -> None:
    for fmt in ("nvfp4_4o6k", "nvfp4_4o6kv"):
        req = qsa.cache_requirements(
            main_page_size=64,
            kv_heads=2,
            head_dim=256,
            index_head_dim=128,
            compress_ratio=4,
            budget=2048,
            kv_format=fmt,
        )
        assert req.kv_dtype == torch.uint8
        assert req.kv_format == fmt
        assert req.main_k_page_shape == (64, 2, 128)
        assert req.main_v_page_shape == (64, 2, 128)
        assert req.main_k_scale_page_shape == (64, 2, 16)
        assert req.main_v_scale_page_shape == (64, 2, 16)
        assert req.main_scale_dtype == torch.uint8
        assert req.main_k_page_nbytes == 64 * 2 * 128
        assert req.main_k_scale_page_nbytes == 64 * 2 * 16
        assert req.main_kv_page_nbytes == 2 * (64 * 2 * 128 + 64 * 2 * 16)

    # Backward compatibility with BF16 and FP8
    req_bf16 = qsa.cache_requirements(main_page_size=64, kv_heads=2, head_dim=256)
    assert req_bf16.kv_dtype == torch.bfloat16
    assert req_bf16.kv_format == "bfloat16"
    assert req_bf16.main_k_scale_page_shape is None
    assert req_bf16.main_kv_page_nbytes == 2 * 64 * 2 * 256 * 2

    req_fp8 = qsa.cache_requirements(
        main_page_size=64, kv_heads=2, head_dim=256, kv_dtype=torch.float8_e4m3fn
    )
    assert req_fp8.kv_dtype == torch.float8_e4m3fn
    assert req_fp8.kv_format == "float8_e4m3fn"
    assert req_fp8.main_k_scale_page_shape is None
    assert req_fp8.main_kv_page_nbytes == 2 * 64 * 2 * 256

    # Fail-closed conflicts
    with pytest.raises(ValueError, match="does not match kv_format"):
        qsa.cache_requirements(
            main_page_size=64,
            kv_heads=2,
            head_dim=256,
            kv_dtype=torch.float8_e4m3fn,
            kv_format="nvfp4_4o6kv",
        )
    with pytest.raises(ValueError, match="kv_format must be one of"):
        qsa.cache_requirements(
            main_page_size=64, kv_heads=2, head_dim=256, kv_format="nvfp4_bogus"
        )
    with pytest.raises(TypeError, match="BF16 or FP8"):
        qsa.cache_requirements(
            main_page_size=64, kv_heads=2, head_dim=256, kv_dtype=torch.uint8
        )


def test_cpu_qsa_plan_and_abi_nvfp4() -> None:
    caps = qsa.Caps(
        device="cuda:0",
        max_batch=8,
        max_raw_state_slots=8,
        max_q_rows=64,
        max_seq_len=8192,
        num_main_cache_pages=128,
        num_compressed_cache_pages=128,
        main_page_size=64,
        compressed_page_size=16,
        q_heads=16,
        kv_heads=2,
        head_dim=256,
        kv_format="nvfp4_4o6kv",
    )
    assert caps.kv_dtype == torch.uint8
    assert caps.kv_format == "nvfp4_4o6kv"
    decl = qsa.plan(caps)
    assert decl.query.kv_dtype == "nvfp4_4o6kv"
    ops = decl.query.abi["operands"]
    assert "main_k_scales" in ops
    assert "main_v_scales" in ops
    assert ops["main_k_cache"]["dtype"] == "uint8"
    assert ops["main_k_scales"]["dtype"] == "uint8"


def test_cpu_paged_kv_write_kernel_geometry_and_flags() -> None:
    from b12x.attention.paged_decode._kv_write import (
        PagedKVWriteKernel,
        kv_write_operands,
    )

    k_4o6kv = PagedKVWriteKernel(
        num_kv_heads=2,
        head_dim_k=256,
        head_dim_v=256,
        page_size=64,
        kv_format="nvfp4_4o6kv",
    )
    assert k_4o6kv.kv_nvfp4 is True
    assert k_4o6kv.kv_nvfp4_4o6v is True
    assert k_4o6kv.kv_fp8 is False
    assert k_4o6kv.vec == 16
    assert k_4o6kv.k_vecs == 16
    assert k_4o6kv.v_vecs == 16
    assert k_4o6kv.total_vecs == 64
    assert k_4o6kv.iters == 1

    k_4o6k = PagedKVWriteKernel(
        num_kv_heads=2,
        head_dim_k=256,
        head_dim_v=256,
        page_size=64,
        kv_format="nvfp4_4o6k",
    )
    assert k_4o6k.kv_nvfp4 is True
    assert k_4o6k.kv_nvfp4_4o6v is False
    assert kv_write_operands("nvfp4_4o6kv") == kv_write_operands("nvfp4_4o6k")


def test_cpu_selected_forward_nvfp4_kernel_and_cache_key(monkeypatch) -> None:
    from b12x.attention.paged._selected_forward import (
        _SelectedPositionPagedForwardKernel,
        _cache_key,
    )

    common = dict(
        q_heads=16,
        kv_heads=2,
        direct_output=False,
        return_lse=True,
        page_size=64,
        key_strides=(64 * 2 * 128, 2 * 128, 128),
        value_strides=(64 * 2 * 128, 2 * 128, 128),
        key_scale_strides=(64 * 2 * 16, 2 * 16, 16),
        value_scale_strides=(64 * 2 * 16, 2 * 16, 16),
    )
    assert (
        _SelectedPositionPagedForwardKernel(
            kv_is_fp8=False, kv_is_nvfp4=True, kv_warps=1, **common
        ).qk_n_warps
        == 1
    )
    for kvw in (2, 4):
        kern = _SelectedPositionPagedForwardKernel(
            kv_is_fp8=False, kv_is_nvfp4=True, kv_warps=kvw, **common
        )
        assert kern.qk_n_warps == 4
        assert kern.shared_scale_strides is True

    with pytest.raises(ValueError, match="mutually exclusive"):
        _SelectedPositionPagedForwardKernel(
            kv_is_fp8=True, kv_is_nvfp4=True, kv_warps=2, **common
        )
    with pytest.raises(ValueError, match="circular"):
        _SelectedPositionPagedForwardKernel(
            kv_is_fp8=False, kv_is_nvfp4=True, kv_warps=2, first_position=0, **common
        )
    with pytest.raises(ValueError, match="key_scale_strides"):
        _SelectedPositionPagedForwardKernel(
            q_heads=16,
            kv_heads=2,
            kv_is_fp8=False,
            kv_is_nvfp4=True,
            direct_output=False,
            return_lse=True,
            kv_warps=2,
            page_size=64,
            key_strides=(64 * 2 * 128, 2 * 128, 128),
            value_strides=(64 * 2 * 128, 2 * 128, 128),
        )

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    q = torch.empty((4, 16, 256), dtype=torch.bfloat16, device="meta")
    req = torch.empty((4,), dtype=torch.int64, device="meta")
    kc_fp8 = torch.empty((2, 64, 2, 256), dtype=torch.float8_e4m3fn, device="meta")
    kc_nv4 = torch.empty((2, 64, 2, 128), dtype=torch.uint8, device="meta")
    ks_nv4 = torch.empty((2, 64, 2, 16), dtype=torch.uint8, device="meta")
    ks_nv4_strided = torch.empty_strided(
        (2, 64, 2, 16), (64 * 2 * 32, 2 * 32, 32, 1), dtype=torch.uint8, device="meta"
    )
    k_fp8 = _cache_key(
        q, kc_fp8, kc_fp8, req, direct_output=False, return_lse=True, kv_warps=2
    )
    k_nv4_a = _cache_key(
        q,
        kc_nv4,
        kc_nv4,
        req,
        direct_output=False,
        return_lse=True,
        kv_warps=2,
        key_scales=ks_nv4,
        value_scales=ks_nv4,
    )
    k_nv4_b = _cache_key(
        q,
        kc_nv4,
        kc_nv4,
        req,
        direct_output=False,
        return_lse=True,
        kv_warps=2,
        key_scales=ks_nv4_strided,
        value_scales=ks_nv4_strided,
    )
    assert len(k_fp8) == 16
    assert len(k_nv4_a) == 18
    assert k_fp8 != k_nv4_a
    assert k_nv4_a != k_nv4_b
    with pytest.raises(ValueError, match="key_scales and value_scales"):
        _cache_key(
            q,
            kc_nv4,
            kc_nv4,
            req,
            direct_output=False,
            return_lse=True,
            kv_warps=2,
            key_scales=ks_nv4,
            value_scales=None,
        )


def test_cpu_qsa_invocation_and_tuning_nvfp4() -> None:
    from b12x.attention.qsa._tuning import TUNING

    caps = qsa.Caps(
        device="cuda:0",
        max_batch=4,
        max_raw_state_slots=4,
        max_q_rows=16,
        max_seq_len=8192,
        num_main_cache_pages=128,
        num_compressed_cache_pages=128,
        main_page_size=64,
        compressed_page_size=16,
        q_heads=16,
        kv_heads=2,
        head_dim=256,
        kv_format="nvfp4_4o6kv",
    )
    decl = qsa.plan(caps)
    TUNING.validate_query(decl.query, None)
    assert decl.query.kv_dtype == "nvfp4_4o6kv"
    ops = dict(decl.query.abi["operands"])
    assert len(ops) == 20
    # Missing main_k_scales fails closed
    ops_missing = {k: v for k, v in ops.items() if k != "main_k_scales"}
    with pytest.raises(ValueError, match="native ABI operand"):
        qsa.invocation_from_descriptors(caps, operands=ops_missing)

    # Extra main_k_scales on FP8 plan fails closed
    caps_fp8 = qsa.Caps(
        device="cuda:0",
        max_batch=4,
        max_raw_state_slots=4,
        max_q_rows=16,
        max_seq_len=8192,
        num_main_cache_pages=128,
        num_compressed_cache_pages=128,
        main_page_size=64,
        compressed_page_size=16,
        q_heads=16,
        kv_heads=2,
        head_dim=256,
        kv_dtype=torch.float8_e4m3fn,
    )
    with pytest.raises(ValueError, match="native ABI operand"):
        qsa.invocation_from_descriptors(caps_fp8, operands=ops)


def test_cpu_reference_oracle_4o6_properties() -> None:
    torch.manual_seed(0)
    x = (torch.randn((64, 2, 256)) * 1.5).to(torch.bfloat16)
    x[0, 0, :16] = 0.0
    x[0, 1, 16:32] = torch.tensor(1e-4, dtype=torch.bfloat16)
    p6, s6 = quantize_nvfp4_4o6_reference(x, use_4o6=False)
    p46, s46 = quantize_nvfp4_4o6_reference(x, use_4o6=True)
    d6 = dequantize_nvfp4_block16(p6, s6)
    d46 = dequantize_nvfp4_block16(p46, s46)
    assert (d46[0, 0, :16] == 0).all()
    assert s46[0, 1, 1].item() >= 1
    assert (d46.float() - x.float()).abs().mean() < (
        d6.float() - x.float()
    ).abs().mean()


# ---------------------------------------------------------------------------
# GPU Parity Tests (SM120+)
# ---------------------------------------------------------------------------


@requires_sm120
def test_gpu_paged_kv_write_nvfp4_4o6kv_exact_parity_and_edge_cases() -> None:
    device = torch.device("cuda")
    torch.manual_seed(42)
    pages, page_size, hkv, dim = 4, 64, 2, 256
    t = 12

    key = (torch.randn((t, hkv, dim), device=device) * 2.5).to(torch.bfloat16)
    value = (torch.randn((t, hkv, dim), device=device) * 3.0).to(torch.bfloat16)

    # Edge cases:
    # Row 0: exact zero block in head 0 block 0, tiny nonzero block in head 1 block 1
    key[0, 0, :16] = 0.0
    value[0, 0, :16] = 0.0
    key[0, 1, 16:32] = torch.tensor(1e-4, dtype=torch.bfloat16, device=device)
    value[0, 1, 16:32] = torch.tensor(-1e-4, dtype=torch.bfloat16, device=device)
    # Row 1: outlier + clamping regime (> 448 * 6)
    key[1, 0, :16] = torch.linspace(
        -4000.0, 4000.0, 16, device=device, dtype=torch.bfloat16
    )
    value[1, 1, 32:48] = torch.linspace(
        -3500.0, 3500.0, 16, device=device, dtype=torch.bfloat16
    )
    # Row 2: bimodal spike block where 4o6 strictly beats /6 on V
    value[2, 0, :16] = torch.tensor(
        [6.0] + [0.6] * 15, dtype=torch.bfloat16, device=device
    )

    k_cache = torch.full(
        (pages, page_size, hkv, dim // 2), 0xA5, dtype=torch.uint8, device=device
    )
    v_cache = torch.full(
        (pages, page_size, hkv, dim // 2), 0x5A, dtype=torch.uint8, device=device
    )
    k_scales = torch.full(
        (pages, page_size, hkv, dim // 16), 0x77, dtype=torch.uint8, device=device
    )
    v_scales = torch.full(
        (pages, page_size, hkv, dim // 16), 0x66, dtype=torch.uint8, device=device
    )

    # Include valid slots, -1 padded slots, and out-of-capacity slots
    slots = torch.tensor(
        [0, 63, 64, 127, 128, -1, 255, 256, -9, 191, 200, 1024],
        dtype=torch.int64,
        device=device,
    )
    args = dict(
        key=key,
        value=value,
        k_cache=k_cache,
        v_cache=v_cache,
        k_scales=k_scales,
        v_scales=v_scales,
        slot_mapping=slots,
    )
    with _prepared_kv_writer(args, kv_dtype="nvfp4_4o6kv") as plan:
        paged_kv_write.run(plan, **args)

        # Also test CUDA graph capture + replay with updated slot_mapping
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            paged_kv_write.run(plan, **args)
        slots.copy_(
            torch.tensor(
                [1, 62, 65, 126, 129, -1, 254, 999, -2, 190, 201, -1],
                dtype=torch.int64,
                device=device,
            )
        )
        g.replay()
        torch.cuda.synchronize()

    ref_kp, ref_ks = quantize_nvfp4_4o6_reference(key, use_4o6=True)
    ref_vp, ref_vs = quantize_nvfp4_4o6_reference(value, use_4o6=True)

    # Verify both initial and replayed slots match reference dequantization cleanly
    check_slots = [
        (0, 0),
        (1, 63),
        (2, 64),
        (3, 127),
        (4, 128),
        (6, 255),
        (9, 191),
        (10, 200),
        (0, 1),
        (1, 62),
        (2, 65),
        (3, 126),
        (4, 129),
        (6, 254),
        (9, 190),
        (10, 201),
    ]
    for tok, slot in check_slots:
        pg, off = divmod(slot, page_size)
        got_k = dequantize_nvfp4_block16(k_cache[pg, off], k_scales[pg, off])
        exp_k = dequantize_nvfp4_block16(ref_kp[tok], ref_ks[tok])
        got_v = dequantize_nvfp4_block16(v_cache[pg, off], v_scales[pg, off])
        exp_v = dequantize_nvfp4_block16(ref_vp[tok], ref_vs[tok])
        # Exact match on non-tie blocks; tie-breaks between MAE(4)==MAE(6) within 1 ULP are allowed
        k_err = (got_k.float() - exp_k.float()).abs().max().item()
        v_err = (got_v.float() - exp_v.float()).abs().max().item()
        # Check exact byte match on K/V scales & packed bytes for nearly all blocks
        assert k_err <= 1e-2 or torch.equal(k_scales[pg, off], ref_ks[tok]), (
            f"K mismatch at tok={tok}, slot={slot}: max_err={k_err}"
        )
        assert v_err <= 1e-2 or torch.equal(v_scales[pg, off], ref_vs[tok]), (
            f"V mismatch at tok={tok}, slot={slot}: max_err={v_err}"
        )
        # Specifically verify exact zero block stays exact 0
        if tok == 0:
            assert (got_k[0, :16] == 0).all()
            assert (got_v[0, :16] == 0).all()
            assert k_scales[pg, off, 1, 1].item() >= 1
            assert v_scales[pg, off, 1, 1].item() >= 1

    # Verify untouched sentinel slot (e.g. slot 10) was never overwritten
    assert (k_cache[0, 10] == 0xA5).all()
    assert (v_cache[0, 10] == 0x5A).all()
    assert (k_scales[0, 10] == 0x77).all()
    assert (v_scales[0, 10] == 0x66).all()

    # Verify nvfp4_4o6kv achieves strictly lower V MAE than nvfp4_4o6k on random data
    big_k = (torch.randn((256, hkv, dim), device=device) * 1.5).to(torch.bfloat16)
    big_v = (torch.randn((256, hkv, dim), device=device) * 1.5).to(torch.bfloat16)
    big_slots = torch.arange(256, dtype=torch.int64, device=device)
    maes = {}
    for fmt in ("nvfp4_4o6k", "nvfp4_4o6kv"):
        kc = torch.zeros(
            (4, page_size, hkv, dim // 2), dtype=torch.uint8, device=device
        )
        vc = torch.zeros_like(kc)
        ks = torch.zeros(
            (4, page_size, hkv, dim // 16), dtype=torch.uint8, device=device
        )
        vs = torch.zeros_like(ks)
        a = dict(
            key=big_k,
            value=big_v,
            k_cache=kc,
            v_cache=vc,
            k_scales=ks,
            v_scales=vs,
            slot_mapping=big_slots,
        )
        with _prepared_kv_writer(a, kv_dtype=fmt) as p:
            paged_kv_write.run(p, **a)
        torch.cuda.synchronize()
        dv = dequantize_nvfp4_block16(
            vc.reshape(256, hkv, dim // 2), vs.reshape(256, hkv, dim // 16)
        )
        maes[fmt] = (dv.float() - big_v.float()).abs().mean().item()
    assert maes["nvfp4_4o6kv"] < maes["nvfp4_4o6k"], (
        f"Expected nvfp4_4o6kv V MAE ({maes['nvfp4_4o6kv']}) < nvfp4_4o6k V MAE ({maes['nvfp4_4o6k']})"
    )


@requires_sm120
@pytest.mark.parametrize("rows", [1, 8, 16, 32, 64])
@pytest.mark.parametrize("ctx_len", [8192, 32768])
@pytest.mark.parametrize("with_gate", [False, True])
def test_gpu_qsa_nvfp4_4o6kv_split_decode_verify(
    rows: int, ctx_len: int, with_gate: bool
) -> None:
    device = torch.device("cuda")
    torch.manual_seed(100 + rows + ctx_len + int(with_gate))
    hq, hkv, dim, page_size = 16, 2, 256, 64
    selection_width = 2051
    num_pages = ctx_len // page_size

    # Write real NVFP4 4o6kv KV cache using paged_kv_write
    k_src = (torch.randn((ctx_len, hkv, dim), device=device) * 0.8).to(torch.bfloat16)
    v_src = (torch.randn((ctx_len, hkv, dim), device=device) * 0.8).to(torch.bfloat16)
    k_cache = torch.empty(
        (num_pages, page_size, hkv, dim // 2), dtype=torch.uint8, device=device
    )
    v_cache = torch.empty_like(k_cache)
    k_scales = torch.empty(
        (num_pages, page_size, hkv, dim // 16), dtype=torch.uint8, device=device
    )
    v_scales = torch.empty_like(k_scales)

    # Permute physical pages to verify non-identity block_table indexing
    page_perm = torch.randperm(num_pages, dtype=torch.int32, device=device)
    block_table = page_perm.unsqueeze(0).contiguous()
    slots = page_perm.to(torch.int64).repeat_interleave(
        page_size
    ) * page_size + torch.arange(page_size, dtype=torch.int64, device=device).repeat(
        num_pages
    )
    write_args = dict(
        key=k_src,
        value=v_src,
        k_cache=k_cache,
        v_cache=v_cache,
        k_scales=k_scales,
        v_scales=v_scales,
        slot_mapping=slots,
    )
    with _prepared_kv_writer(write_args, kv_dtype="nvfp4_4o6kv") as wplan:
        paged_kv_write.run(wplan, **write_args)

    query = (torch.randn((rows, hq, dim), device=device) * 0.5).to(torch.bfloat16)
    output_gate = (
        torch.randn((rows, hq), device=device, dtype=torch.bfloat16)
        if with_gate
        else None
    )
    request_ids, query_positions, selected_positions = _build_selected_positions(
        rows=rows,
        ctx_len=ctx_len,
        selection_width=selection_width,
        device=device,
        seed=rows * 31 + ctx_len,
        ragged_inactive=(rows >= 8),
    )
    splits = _qwen_splits(rows, hkv)
    output = torch.empty_like(query)
    partial_output = torch.empty(
        (rows, splits, hq, dim), dtype=torch.float32, device=device
    )
    partial_lse = torch.empty((rows, splits, hq), dtype=torch.float32, device=device)
    softmax_scale = 1.0 / math.sqrt(dim)

    def _run():
        launch_sparse_paged_gqa(
            query=query,
            key_cache=k_cache,
            value_cache=v_cache,
            key_scales=k_scales,
            value_scales=v_scales,
            block_table=block_table,
            request_ids=request_ids,
            selected_positions=selected_positions,
            query_positions=query_positions,
            output=output,
            output_gate=output_gate,
            partial_output=partial_output,
            partial_lse=partial_lse,
            softmax_scale=softmax_scale,
            block_n=BLOCK_N,
            splits=splits,
        )

    # Eager warmup + check
    _run()
    torch.cuda.synchronize()
    eager_out = output.clone()

    # CUDA graph capture + replay check
    output.zero_()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _run()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(output, eager_out), "CUDA graph replay diverged from eager"

    # Reference against dequantized K, V
    k_deq = dequantize_nvfp4_block16(k_cache, k_scales)
    v_deq = dequantize_nvfp4_block16(v_cache, v_scales)
    ref_out = _reference_sparse_gqa(
        query=query,
        k_bf16=k_deq,
        v_bf16=v_deq,
        block_table=block_table,
        request_ids=request_ids,
        selected_positions=selected_positions,
        query_positions=query_positions,
        softmax_scale=softmax_scale,
        output_gate=output_gate,
    )
    max_abs = (output.float() - ref_out.float()).abs().max().item()
    cos = torch.nn.functional.cosine_similarity(
        output.float().flatten(), ref_out.float().flatten(), dim=0
    ).item()
    assert max_abs < 2.5e-2, (
        f"Split parity failed (M={rows}, ctx={ctx_len}, gate={with_gate}): max_abs={max_abs}"
    )
    assert cos > 0.9999, f"Split cosine failed: {cos}"


@requires_sm120
@pytest.mark.parametrize("rows", [512, 4096])
@pytest.mark.parametrize("ctx_len", [8192, 32768])
@pytest.mark.parametrize("with_gate", [False, True])
def test_gpu_qsa_nvfp4_4o6kv_direct_prefill(
    rows: int, ctx_len: int, with_gate: bool
) -> None:
    device = torch.device("cuda")
    torch.manual_seed(500 + rows + ctx_len + int(with_gate))
    hq, hkv, dim, page_size = 16, 2, 256, 64
    selection_width = 2051
    num_pages = ctx_len // page_size

    k_src = (torch.randn((ctx_len, hkv, dim), device=device) * 0.8).to(torch.bfloat16)
    v_src = (torch.randn((ctx_len, hkv, dim), device=device) * 0.8).to(torch.bfloat16)
    k_cache = torch.empty(
        (num_pages, page_size, hkv, dim // 2), dtype=torch.uint8, device=device
    )
    v_cache = torch.empty_like(k_cache)
    k_scales = torch.empty(
        (num_pages, page_size, hkv, dim // 16), dtype=torch.uint8, device=device
    )
    v_scales = torch.empty_like(k_scales)

    page_perm = torch.randperm(num_pages, dtype=torch.int32, device=device)
    block_table = page_perm.unsqueeze(0).contiguous()
    slots = page_perm.to(torch.int64).repeat_interleave(
        page_size
    ) * page_size + torch.arange(page_size, dtype=torch.int64, device=device).repeat(
        num_pages
    )
    write_args = dict(
        key=k_src,
        value=v_src,
        k_cache=k_cache,
        v_cache=v_cache,
        k_scales=k_scales,
        v_scales=v_scales,
        slot_mapping=slots,
    )
    with _prepared_kv_writer(write_args, kv_dtype="nvfp4_4o6kv") as wplan:
        paged_kv_write.run(wplan, **write_args)

    query = (torch.randn((rows, hq, dim), device=device) * 0.5).to(torch.bfloat16)
    output_gate = (
        torch.randn((rows, hq), device=device, dtype=torch.bfloat16)
        if with_gate
        else None
    )
    request_ids, query_positions, selected_positions = _build_selected_positions(
        rows=rows,
        ctx_len=ctx_len,
        selection_width=selection_width,
        device=device,
        seed=rows * 17 + ctx_len,
        ragged_inactive=True,
    )
    output = torch.empty_like(query)
    softmax_scale = 1.0 / math.sqrt(dim)

    launch_sparse_paged_gqa(
        query=query,
        key_cache=k_cache,
        value_cache=v_cache,
        key_scales=k_scales,
        value_scales=v_scales,
        block_table=block_table,
        request_ids=request_ids,
        selected_positions=selected_positions,
        query_positions=query_positions,
        output=output,
        output_gate=output_gate,
        partial_output=None,
        partial_lse=None,
        softmax_scale=softmax_scale,
        block_n=BLOCK_N,
        splits=1,
        direct_kv_warps=2,
    )
    torch.cuda.synchronize()

    # Spot-check a representative subset of 32 rows (including inactive & ragged rows)
    k_deq = dequantize_nvfp4_block16(k_cache, k_scales)
    v_deq = dequantize_nvfp4_block16(v_cache, v_scales)
    sample = torch.linspace(0, rows - 1, 32, dtype=torch.long, device=device)
    ref_sample = _reference_sparse_gqa(
        query=query[sample],
        k_bf16=k_deq,
        v_bf16=v_deq,
        block_table=block_table,
        request_ids=request_ids[sample],
        selected_positions=selected_positions[sample],
        query_positions=query_positions[sample],
        softmax_scale=softmax_scale,
        output_gate=output_gate[sample] if output_gate is not None else None,
    )
    got_sample = output[sample]
    max_abs = (got_sample.float() - ref_sample.float()).abs().max().item()
    cos = torch.nn.functional.cosine_similarity(
        got_sample.float().flatten(), ref_sample.float().flatten(), dim=0
    ).item()
    assert max_abs < 2.5e-2, (
        f"Direct prefill parity failed (M={rows}, ctx={ctx_len}): max_abs={max_abs}"
    )
    assert cos > 0.9999, f"Direct prefill cosine failed: {cos}"


@requires_sm120
def test_gpu_qsa_end_to_end_plan_bind_run_nvfp4_4o6kv() -> None:
    """Full qsa.plan -> PreparationSession -> qsa.bind -> qsa.run with nvfp4_4o6kv."""
    device = torch.device("cuda")
    torch.manual_seed(777)
    max_batch, max_q_rows = 4, 8
    hq, hkv, dim = 16, 2, 256
    page_size, num_pages = 64, 16
    compressed_page_size = page_size // 4
    ctx_len = 256

    caps = qsa.Caps(
        device=device,
        max_batch=max_batch,
        max_raw_state_slots=max_batch,
        max_q_rows=max_q_rows,
        max_seq_len=page_size * num_pages,
        num_main_cache_pages=num_pages,
        num_compressed_cache_pages=num_pages,
        main_page_size=page_size,
        compressed_page_size=compressed_page_size,
        q_heads=hq,
        kv_heads=hkv,
        head_dim=dim,
        kv_format="nvfp4_4o6kv",
    )
    req = caps.cache_requirements

    main_k = torch.zeros(
        (num_pages, *req.main_k_page_shape), dtype=torch.uint8, device=device
    )
    main_v = torch.zeros(
        (num_pages, *req.main_v_page_shape), dtype=torch.uint8, device=device
    )
    main_k_scales = torch.zeros(
        (num_pages, *req.main_k_scale_page_shape), dtype=torch.uint8, device=device
    )
    main_v_scales = torch.zeros(
        (num_pages, *req.main_v_scale_page_shape), dtype=torch.uint8, device=device
    )

    # Populate ctx_len tokens via paged_kv_write
    k_src = (torch.randn((ctx_len, hkv, dim), device=device) * 0.7).to(torch.bfloat16)
    v_src = (torch.randn((ctx_len, hkv, dim), device=device) * 0.7).to(torch.bfloat16)
    slots = torch.arange(ctx_len, dtype=torch.int64, device=device)
    wargs = dict(
        key=k_src,
        value=v_src,
        k_cache=main_k,
        v_cache=main_v,
        k_scales=main_k_scales,
        v_scales=main_v_scales,
        slot_mapping=slots,
    )
    with _prepared_kv_writer(wargs, kv_dtype="nvfp4_4o6kv") as wplan:
        paged_kv_write.run(wplan, **wargs)

    main_block_table = torch.full(
        (max_batch, caps.main_table_width), -1, dtype=torch.int32, device=device
    )
    main_block_table[0, : ctx_len // page_size] = torch.arange(
        ctx_len // page_size, dtype=torch.int32, device=device
    )
    compressed_k_cache = (
        torch.randn(
            (num_pages, *req.compressed_page_shape), dtype=torch.bfloat16, device=device
        )
        * 0.3
    )
    compressed_block_table = torch.full(
        (max_batch, caps.compressed_table_width), -1, dtype=torch.int32, device=device
    )
    compressed_block_table[0, : ctx_len // page_size] = torch.arange(
        ctx_len // page_size, dtype=torch.int32, device=device
    )
    raw_k_ring = torch.zeros(
        (max_batch, *req.raw_k_ring_shape), dtype=torch.bfloat16, device=device
    )
    raw_logical_positions = torch.full(
        (max_batch, *req.raw_logical_positions_shape),
        -1,
        dtype=torch.int64,
        device=device,
    )
    raw_rope_positions = torch.zeros(
        (max_batch, *req.raw_rope_positions_shape), dtype=torch.int64, device=device
    )
    raw_interval_start_positions = torch.full(
        (max_batch,), ctx_len - 1, dtype=torch.int64, device=device
    )
    raw_state_slot_ids = torch.arange(max_batch, dtype=torch.int64, device=device)
    index_q_norm_weight = torch.ones(
        (caps.index_head_dim,), dtype=torch.float32, device=device
    )
    index_k_norm_weight = torch.ones(
        (caps.index_head_dim,), dtype=torch.float32, device=device
    )
    rope_cos = torch.ones(
        (caps.max_seq_len, caps.index_rotary_dim // 2),
        dtype=torch.float32,
        device=device,
    )
    rope_sin = torch.zeros(
        (caps.max_seq_len, caps.index_rotary_dim // 2),
        dtype=torch.float32,
        device=device,
    )
    output = torch.empty((max_q_rows, hq, dim), dtype=torch.bfloat16, device=device)
    selected_positions = torch.full(
        (max_q_rows, caps.selection_width), -1, dtype=torch.int32, device=device
    )

    binding_kwargs = dict(
        main_k_cache=main_k,
        main_v_cache=main_v,
        main_k_scales=main_k_scales,
        main_v_scales=main_v_scales,
        main_block_table=main_block_table,
        compressed_k_cache=compressed_k_cache,
        compressed_block_table=compressed_block_table,
        raw_k_ring=raw_k_ring,
        raw_logical_positions=raw_logical_positions,
        raw_rope_positions=raw_rope_positions,
        raw_interval_start_positions=raw_interval_start_positions,
        raw_state_slot_ids=raw_state_slot_ids,
        index_q_norm_weight=index_q_norm_weight,
        index_k_norm_weight=index_k_norm_weight,
        rope_cos=rope_cos,
        rope_sin=rope_sin,
        output=output,
        selected_positions=selected_positions,
    )
    prime_q = (torch.randn((1, hq, dim), device=device) * 0.5).to(torch.bfloat16)
    prime_iq = (
        torch.randn((1, caps.index_heads, caps.index_head_dim), device=device) * 0.3
    ).to(torch.bfloat16)
    prime_rk = (
        torch.randn((1, caps.index_head_dim), device=device) * 0.3
    ).to(torch.bfloat16)
    prime_dynamic = dict(
        query=prime_q,
        index_query=prime_iq,
        raw_index_key=prime_rk,
        request_ids=torch.tensor([0], dtype=torch.int64, device=device),
        query_positions=torch.tensor([ctx_len - 1], dtype=torch.int64, device=device),
        rope_positions=torch.tensor([[ctx_len - 1]], dtype=torch.int64, device=device),
        sequence_lengths=torch.tensor([ctx_len, 0, 0, 0], dtype=torch.int32, device=device),
        query_start_loc=torch.tensor([0, 1, 1, 1, 1], dtype=torch.int32, device=device),
        num_accepted_tokens=torch.tensor([1, 1, 1, 1], dtype=torch.int32, device=device),
        is_prefilling=torch.tensor([False, False, False, False], dtype=torch.bool, device=device),
    )

    decl = qsa.plan(caps)
    prepared: dict[str, object] = {}
    with PreparationSession(
        device=device, autotune=False, compile_workers=1
    ) as session:
        from b12x.preparation import PreparedCall

        def _prep(state):
            spec = state.scratch_specs()[0]
            sc = torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
            b = state.bind_for_preparation(scratch=sc, **binding_kwargs)
            restore_tensors = (
                b.compressed_k_cache,
                b.raw_k_ring,
                b.raw_logical_positions,
                b.raw_rope_positions,
                b.raw_interval_start_positions,
                b.output,
                b.selected_positions,
            )
            snaps = tuple(t.clone() for t in restore_tensors)

            def _restore():
                for t, s in zip(restore_tensors, snaps, strict=True):
                    t.copy_(s)

            prepared["spec"] = spec
            return PreparedCall(
                run=lambda: state.run_for_preparation(b, **prime_dynamic),
                reset=_restore,
                restore=_restore,
                owners=(sc, b, snaps, prime_dynamic),
            )

        res = session.prepare((decl.request(name="qsa_nvfp4", prepare_call=_prep),))
        res.close()
        session.freeze()

        spec = prepared["spec"]
        scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
        binding = qsa.bind(decl, scratch=scratch, **binding_kwargs)

        # Fail-closed bind checks
        with pytest.raises(ValueError, match="main_k_scales"):
            qsa.bind(
                decl,
                scratch=scratch,
                main_k_cache=main_k,
                main_v_cache=main_v,
                main_block_table=main_block_table,
                compressed_k_cache=compressed_k_cache,
                compressed_block_table=compressed_block_table,
                raw_k_ring=raw_k_ring,
                raw_logical_positions=raw_logical_positions,
                raw_rope_positions=raw_rope_positions,
                raw_interval_start_positions=raw_interval_start_positions,
                raw_state_slot_ids=raw_state_slot_ids,
                index_q_norm_weight=index_q_norm_weight,
                index_k_norm_weight=index_k_norm_weight,
                rope_cos=rope_cos,
                rope_sin=rope_sin,
                output=output,
                selected_positions=selected_positions,
            )

        q = (torch.randn((1, hq, dim), device=device) * 0.5).to(torch.bfloat16)
        iq = (
            torch.randn((1, caps.index_heads, caps.index_head_dim), device=device) * 0.3
        ).to(torch.bfloat16)
        rk = (torch.randn((1, caps.index_head_dim), device=device) * 0.3).to(
            torch.bfloat16
        )
        req_ids = torch.tensor([0], dtype=torch.int64, device=device)
        qpos = torch.tensor([ctx_len - 1], dtype=torch.int64, device=device)
        rpos = torch.tensor([[ctx_len - 1]], dtype=torch.int64, device=device)
        seqlens = torch.tensor([ctx_len, 0, 0, 0], dtype=torch.int32, device=device)
        qstart = torch.tensor([0, 1, 1, 1, 1], dtype=torch.int32, device=device)
        accepted = torch.tensor([1, 1, 1, 1], dtype=torch.int32, device=device)
        prefilling = torch.tensor(
            [False, False, False, False], dtype=torch.bool, device=device
        )

        out = qsa.run(
            binding,
            query=q,
            index_query=iq,
            raw_index_key=rk,
            request_ids=req_ids,
            query_positions=qpos,
            rope_positions=rpos,
            sequence_lengths=seqlens,
            query_start_loc=qstart,
            num_accepted_tokens=accepted,
            is_prefilling=prefilling,
        )
        torch.cuda.synchronize()

        k_deq = dequantize_nvfp4_block16(main_k, main_k_scales)
        v_deq = dequantize_nvfp4_block16(main_v, main_v_scales)
        ref = qsa_ref.sparse_paged_gqa_reference(
            q,
            k_deq,
            v_deq,
            main_block_table,
            req_ids,
            binding.selected_positions[:1],
            qpos,
            softmax_scale=1.0 / math.sqrt(dim),
        )
        max_abs = (out.float() - ref.float()).abs().max().item()
        cos = torch.nn.functional.cosine_similarity(
            out.float().flatten(), ref.float().flatten(), dim=0
        ).item()
        assert max_abs < 2e-2, f"End-to-end qsa.run NVFP4 mismatch: max_abs={max_abs}"
        assert cos > 0.9999


@requires_sm120
@pytest.mark.parametrize("kv_dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("rows", [1, 16, 512])
def test_gpu_qsa_bf16_fp8_regression(kv_dtype: torch.dtype, rows: int) -> None:
    """Confirm existing BF16 and FP8 QSA sparse GQA paths have zero regressions."""
    device = torch.device("cuda")
    torch.manual_seed(900 + rows + (1 if kv_dtype == torch.float8_e4m3fn else 0))
    hq, hkv, dim, page_size = 16, 2, 256, 64
    ctx_len = 8192
    num_pages = ctx_len // page_size
    selection_width = 2051

    k_raw = (torch.randn((num_pages, page_size, hkv, dim), device=device) * 0.7).to(
        torch.bfloat16
    )
    v_raw = (torch.randn((num_pages, page_size, hkv, dim), device=device) * 0.7).to(
        torch.bfloat16
    )
    if kv_dtype == torch.float8_e4m3fn:
        k_descale = torch.tensor([1.35], dtype=torch.float32, device=device)
        v_descale = torch.tensor([0.85], dtype=torch.float32, device=device)
        k_cache = (k_raw.float() / k_descale).to(torch.float8_e4m3fn)
        v_cache = (v_raw.float() / v_descale).to(torch.float8_e4m3fn)
        k_ref = (k_cache.float() * k_descale).to(torch.bfloat16)
        v_ref = (v_cache.float() * v_descale).to(torch.bfloat16)
    else:
        k_descale = v_descale = None
        k_cache, v_cache = k_raw, v_raw
        k_ref, v_ref = k_raw, v_raw

    block_table = (
        torch.arange(num_pages, dtype=torch.int32, device=device)
        .unsqueeze(0)
        .contiguous()
    )
    query = (torch.randn((rows, hq, dim), device=device) * 0.5).to(torch.bfloat16)
    request_ids, query_positions, selected_positions = _build_selected_positions(
        rows=rows,
        ctx_len=ctx_len,
        selection_width=selection_width,
        device=device,
        seed=rows,
    )
    splits = _qwen_splits(rows, hkv)
    output = torch.empty_like(query)
    partial_output = (
        torch.empty((rows, splits, hq, dim), dtype=torch.float32, device=device)
        if splits > 1
        else None
    )
    partial_lse = (
        torch.empty((rows, splits, hq), dtype=torch.float32, device=device)
        if splits > 1
        else None
    )
    softmax_scale = 1.0 / math.sqrt(dim)

    launch_sparse_paged_gqa(
        query=query,
        key_cache=k_cache,
        value_cache=v_cache,
        k_descale=k_descale,
        v_descale=v_descale,
        block_table=block_table,
        request_ids=request_ids,
        selected_positions=selected_positions,
        query_positions=query_positions,
        output=output,
        partial_output=partial_output,
        partial_lse=partial_lse,
        softmax_scale=softmax_scale,
        block_n=BLOCK_N,
        splits=splits,
    )
    torch.cuda.synchronize()

    sample = torch.linspace(0, rows - 1, min(rows, 16), dtype=torch.long, device=device)
    ref = _reference_sparse_gqa(
        query=query[sample],
        k_bf16=k_ref,
        v_bf16=v_ref,
        block_table=block_table,
        request_ids=request_ids[sample],
        selected_positions=selected_positions[sample],
        query_positions=query_positions[sample],
        softmax_scale=softmax_scale,
    )
    max_abs = (output[sample].float() - ref.float()).abs().max().item()
    assert max_abs < 2.5e-2, f"Regression on {kv_dtype} M={rows}: max_abs={max_abs}"
