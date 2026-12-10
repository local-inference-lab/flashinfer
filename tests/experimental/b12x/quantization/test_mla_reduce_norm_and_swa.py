"""GPU numerical-parity tests for PF30.9-3E SWA quant, no-qbf/no-scale-rows, and split-K reduce-norm."""

from __future__ import annotations

import pytest
import torch


def _ref_rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-20) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv * w.float()).to(torch.bfloat16)


def _ref_apply_kv_rope_tail64(
    kv: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    out = kv.float().clone()
    tail = out[:, 448:512]
    even = tail[:, 0::2].clone()
    odd = tail[:, 1::2].clone()
    c = cos.float()
    s = sin.float()
    out[:, 448:512:2] = even * c - odd * s
    out[:, 449:512:2] = odd * c + even * s
    return out.to(torch.bfloat16)


def _ref_pack_swa_mxfp8_rows(
    kv_bf16: torch.Tensor, min_amax: float = 1e-4
) -> torch.Tensor:
    """Reference block-32 E4M3 + UE8M0 SWA row packing [rows, 528] uint8."""
    rows, cols = kv_bf16.shape
    assert cols == 512
    x = kv_bf16.float().view(rows, 16, 32)
    amax = x.abs().amax(dim=-1).clamp(min=min_amax)
    bits = (amax * (1.0 / 448.0)).view(torch.int32)
    exp = ((bits >> 23) & 0xFF) - 127 + ((bits & 0x7FFFFF) != 0).to(torch.int32)
    exp = exp.clamp(-127, 127)
    inv_bits = torch.where(
        exp == 127,
        torch.full_like(exp, 0x00400000),
        (127 - exp) << 23,
    )
    inv_scale = inv_bits.view(torch.float32)
    quant = (x * inv_scale.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    scales = (exp + 127).to(torch.uint8)
    out = torch.empty((rows, 528), dtype=torch.uint8, device=kv_bf16.device)
    out[:, :512] = quant.view(torch.uint8).view(rows, 512)
    out[:, 512:528] = scales
    return out


def _ref_quantize_mxfp8_rows(source: torch.Tensor, min_amax: float = 1e-4):
    blocks = source.float().view(source.shape[0], -1, 32)
    ratio = blocks.abs().amax(-1).clamp_min(min_amax) * (1.0 / 448.0)
    bits = ratio.view(torch.int32)
    exponent = (bits >> 23) + ((bits & 0x7FFFFF) != 0).int()
    scale = (exponent << 23).view(torch.float32)
    values = (blocks / scale[..., None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return values.view_as(source), exponent.to(torch.uint8)


def _dequant_swa_rows(packed: torch.Tensor) -> torch.Tensor:
    rows = packed.shape[0]
    vals = packed[:, :512].view(torch.float8_e4m3fn).float().view(rows, 16, 32)
    sc_u8 = packed[:, 512:528].to(torch.int32)
    scale = torch.ldexp(torch.ones_like(sc_u8, dtype=torch.float32), sc_u8 - 127)
    return (vals * scale.unsqueeze(-1)).view(rows, 512)


@pytest.mark.parametrize("rows", [16, 64, 130])
@pytest.mark.parametrize("write_kv_bf16", [True, False])
def test_mla_norm_mxfp8_pf309_fused_kv_rope_and_swa_quant(
    rows: int, write_kv_bf16: bool
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from b12x.preparation import PreparationSession, PreparedCall
    from b12x.quantization import mla_norm_mxfp8, mxfp8

    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(3090 + rows + int(write_kv_bf16))
    projected = (
        torch.randn((rows, 1792), device=device, generator=gen) * 0.5
    ).bfloat16()
    qw = (torch.randn((1280,), device=device, generator=gen) * 0.25 + 1.0).bfloat16()
    kw = (torch.randn((512,), device=device, generator=gen) * 0.25 + 1.0).bfloat16()
    theta = torch.randn((rows, 32), device=device, dtype=torch.float32, generator=gen)
    cos = torch.cos(theta).contiguous()
    sin = torch.sin(theta).contiguous()

    val_shape, sr_shape, sm_shape = mxfp8.dense_rows_storage_shapes(rows, 1280)
    vals_swa = torch.empty(val_shape, dtype=torch.float8_e4m3fn, device=device)
    sm_swa = torch.zeros(sm_shape, dtype=torch.uint8, device=device)
    kv_bf16_out = (
        torch.empty((rows, 512), dtype=torch.bfloat16, device=device)
        if write_kv_bf16
        else None
    )
    kv_swa_out = torch.empty((rows, 528), dtype=torch.uint8, device=device)

    q_bf_ref = torch.empty((rows, 1280), dtype=torch.bfloat16, device=device)
    kv_ref_raw = torch.empty((rows, 512), dtype=torch.bfloat16, device=device)
    vals_ref = torch.empty(val_shape, dtype=torch.float8_e4m3fn, device=device)
    sr_ref = torch.empty(sr_shape, dtype=torch.uint8, device=device)
    sm_ref = torch.zeros(sm_shape, dtype=torch.uint8, device=device)

    q_spec = mla_norm_mxfp8.Query(
        rows=rows,
        query_features=1280,
        kv_features=512,
        query_weight_dtype="bfloat16",
        kv_weight_dtype="bfloat16",
        kv_rope_dim=64,
        quantize_swa_kv=True,
        write_kv_bf16=write_kv_bf16,
        write_qbf=False,
        write_scale_rows=False,
    )
    q_ref_spec = mla_norm_mxfp8.Query(
        rows=rows,
        query_features=1280,
        kv_features=512,
        query_weight_dtype="bfloat16",
        kv_weight_dtype="bfloat16",
    )
    plan_swa = mla_norm_mxfp8.plan(q_spec, override=mla_norm_mxfp8.Config(False))
    plan_ref = mla_norm_mxfp8.plan(q_ref_spec, override=mla_norm_mxfp8.Config(False))
    req_swa = plan_swa.request(
        name="mla-norm-swa",
        prepare_call=lambda st: PreparedCall(
            run=lambda: st.run(
                projected,
                qw,
                kw,
                None,
                kv_bf16_out,
                vals_swa,
                None,
                sm_swa,
                cos=cos,
                sin=sin,
                kv_swa_out=kv_swa_out,
            ),
        ),
    )
    req_ref = plan_ref.request(
        name="mla-norm-ref",
        prepare_call=lambda st: PreparedCall(
            run=lambda: st.run(
                projected,
                qw,
                kw,
                q_bf_ref,
                kv_ref_raw,
                vals_ref,
                sr_ref,
                sm_ref,
            ),
        ),
    )
    with PreparationSession(
        device=device, autotune=False, compile_workers=2
    ) as session:
        session.prepare((req_swa, req_ref))
        mla_norm_mxfp8.run(
            projected,
            qw,
            kw,
            None,
            kv_bf16_out,
            vals_swa,
            None,
            sm_swa,
            plan=plan_swa,
            cos=cos,
            sin=sin,
            kv_swa_out=kv_swa_out,
        )
        mla_norm_mxfp8.run(
            projected,
            qw,
            kw,
            q_bf_ref,
            kv_ref_raw,
            vals_ref,
            sr_ref,
            sm_ref,
            plan=plan_ref,
        )
    torch.cuda.synchronize(device)

    # 1. Q MXFP8 values and scale_mma match bit-for-bit even with write_qbf=False, write_scale_rows=False!
    assert torch.equal(vals_swa.view(torch.uint8), vals_ref.view(torch.uint8))
    row_i = torch.arange(rows, device=device)[:, None]
    grp_i = torch.arange(40, device=device)[None, :]
    mma_offs = (
        (row_i // 128 * 10 + grp_i // 4) * 512
        + row_i % 32 * 16
        + row_i // 32 % 4 * 4
        + grp_i % 4
    )
    assert torch.equal(sm_swa.view(-1)[mma_offs], sm_ref.view(-1)[mma_offs])

    # 2. KV RMSNorm + tail-64 split-cos/sin RoPE + block-32 SWA MXFP8 parity vs PyTorch reference.
    kv_expected_bf16 = _ref_apply_kv_rope_tail64(
        _ref_rmsnorm(projected[:, 1280:], kw), cos, sin
    )
    if write_kv_bf16:
        max_kv_err = (kv_bf16_out.float() - kv_expected_bf16.float()).abs().max().item()
        assert max_kv_err <= 2e-2, f"kv_bf16 max err {max_kv_err}"

    swa_ref_packed = _ref_pack_swa_mxfp8_rows(kv_expected_bf16)
    dq_got = _dequant_swa_rows(kv_swa_out)
    dq_ref = _dequant_swa_rows(swa_ref_packed)
    max_swa_err = (dq_got - dq_ref).abs().max().item()
    assert max_swa_err <= 5e-2, f"SWA dequant max err {max_swa_err}"

    # 3. Also verify standalone run_swa_quant helper matches bit-for-bit!
    kv_swa_direct = torch.empty_like(kv_swa_out)
    mla_norm_mxfp8.run_swa_quant(
        projected,
        qw,
        kw,
        cos=cos,
        sin=sin,
        kv_rope_dim=64,
        write_kv_bf16=write_kv_bf16,
        out_kv=kv_bf16_out,
        out_swa_mxfp8=kv_swa_direct,
    )
    torch.cuda.synchronize(device)
    assert torch.equal(kv_swa_direct, kv_swa_out)


@pytest.mark.parametrize("slices", [4, 5, 8])
@pytest.mark.parametrize("rows", [16, 64, 96, 128])
@pytest.mark.parametrize("split_angles", [True, False])
def test_mla_reduce_norm_splitk_and_fused_swa_cache_write(
    slices: int, rows: int, split_angles: bool
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from b12x.quantization import mla_norm_mxfp8, mxfp8

    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(
        4100 + slices * 100 + rows + int(split_angles)
    )
    partials = (
        torch.randn(
            (slices, rows, 1792), device=device, dtype=torch.float32, generator=gen
        )
        * 0.25
    )
    qw = (torch.randn((1280,), device=device, generator=gen) * 0.25 + 1.0).bfloat16()
    kw = (torch.randn((512,), device=device, generator=gen) * 0.25 + 1.0).bfloat16()
    theta = torch.randn((rows, 32), device=device, dtype=torch.float32, generator=gen)
    cos = torch.cos(theta).contiguous()
    sin = torch.sin(theta).contiguous()
    angles = (
        torch.cat([cos, sin], dim=-1).contiguous()
        if split_angles
        else torch.stack([cos, sin], dim=-1).contiguous()
    )

    page_size = 64
    num_pages = max(4, (2 * rows + page_size - 1) // page_size + 1)
    swa_cache = torch.zeros(
        (num_pages, page_size * 528), dtype=torch.uint8, device=device
    )
    swa_slots = torch.arange(rows, device=device, dtype=torch.int64) * 2
    swa_slots[0] = -1  # verify negative slot safely skipped!

    projected_out = torch.empty((rows, 1792), dtype=torch.bfloat16, device=device)
    qbf_out = torch.empty((rows, 1280), dtype=torch.bfloat16, device=device)
    kv_out = torch.empty((rows, 512), dtype=torch.bfloat16, device=device)
    val_shape, sr_shape, sm_shape = mxfp8.dense_rows_storage_shapes(rows, 1280)
    vals_out = torch.empty(val_shape, dtype=torch.float8_e4m3fn, device=device)
    sr_out = torch.empty(sr_shape, dtype=torch.float8_e8m0fnu, device=device)
    sm_out = torch.empty(sm_shape, dtype=torch.float8_e8m0fnu, device=device)

    mla_norm_mxfp8.reduce_norm_partials(
        partials,
        qw,
        kw,
        projected_out,
        qbf_out,
        kv_out,
        vals_out,
        sr_out,
        sm_out,
        angles=angles,
        write_projected=True,
        write_qbf=True,
        write_scale_rows=True,
        swa_cache=swa_cache,
        swa_slots=swa_slots,
        swa_page_size=page_size,
        write_kv=True,
    )
    torch.cuda.synchronize(device)

    # Reference computation matching BF16 projection rounding + RMSNorm + tail-64 KV RoPE + MXFP8
    proj_ref = partials.sum(dim=0).to(torch.bfloat16)
    assert (projected_out.float() - proj_ref.float()).abs().max().item() <= 1e-2

    q_ref = _ref_rmsnorm(proj_ref[:, :1280], qw)
    kv_ref = _ref_apply_kv_rope_tail64(_ref_rmsnorm(proj_ref[:, 1280:], kw), cos, sin)
    assert (qbf_out.float() - q_ref.float()).abs().max().item() <= 2e-2
    assert (kv_out.float() - kv_ref.float()).abs().max().item() <= 2e-2

    # Verify Q MXFP8 values + scale_rows + scale_mma match reference bit-for-bit!
    expected_q8, expected_scales = _ref_quantize_mxfp8_rows(qbf_out)
    assert torch.equal(
        vals_out.view(torch.uint8).view(rows, 1280),
        expected_q8.view(torch.uint8),
    )
    assert torch.equal(sr_out.view(torch.uint8).view(rows, 40), expected_scales)

    # Verify fused SWA cache writer wrote exact packed rows at valid slots and skipped slot -1
    swa_ref_rows = _ref_pack_swa_mxfp8_rows(kv_out)
    assert torch.all(swa_cache[0, :528] == 0), (
        "negative slot 0 should not overwrite slot 0"
    )
    for r in (1, min(7, rows - 1), rows - 1):
        slot = int(swa_slots[r].item())
        page = slot // page_size
        off = (slot % page_size) * 528
        got_row = swa_cache[page, off : off + 528].unsqueeze(0)
        ref_row = swa_ref_rows[r : r + 1]
        assert torch.equal(got_row, ref_row), f"row {r} SWA cache mismatch"
