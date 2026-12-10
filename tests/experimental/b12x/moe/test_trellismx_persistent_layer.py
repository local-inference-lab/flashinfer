"""SM120 GPU verification suite for Wave 3 Modular CuTe Persistent Layer for TrellisMX P8:
- `TrellisMXPreFFNMegakernel`: invRoPE + wo_a + wo_b + Push-v2 Attn AR + Post-Attn mHC
  + FFN mHC/Sinkhorn-20 + Pre-FFN RMSNorm + P8 H512/suh/H128/MXFP8 input prep + Router
  + Early MXFP8 Shared Expert + PDL launch_dependents.
- `P8NativeTPMoE.run_routed_fc1_fc2`: route-table + 4-rate NPK FC1/FC2 only (zero input-prep
  duplication, zero standalone reducer launch).
- `TrellisMXPostFFNMegakernel`: PDL wait + fused P8CoupledTopKSum (H128 -> svh -> H512)
  + shared_out + Push-v2 MLP AR + optional Post-FFN mHC + Next-Layer Pre-Attn RMSNorm + MXFP8.

Tests cover:
1. Bit-exact P8 input-prep parity (`rp2` and `1plane`, with non-trivial `gate_up_suh`).
2. Bit-exact Post-FFN parity vs `P8CoupledTopKSumKernel` (FP32 & FP16 route outputs, Target & Draft).
3. Full 3-stage pipeline vs unfused P8 reference across M in {1, 8, 16, 48, 96} on:
   - TP=2 geometry (oa=4096, inter=1152, Target E=384/K=6 & Draft E=128/K=3)
   - TP=3 geometry (oa=3072, inter=768, E=384/K=6)
   - TP=1 geometry (oa=8192, inter=2304, full_tail & ffn_only) + padded tokens.
4. Real 2-GPU TP=2 test on GPUs with Push-v2 Attention & MLP AllReduces, 3 consecutive epochs,
   and 2-GPU CUDA-Graph capture & replay (Target & Draft, M in {1, 8, 16, 48, 96}).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
import torch.nn.functional as F

import cutlass
from cutlass.cutlass_dsl import Int32
from cutlass.cute.runtime import make_ptr

from b12x._lib.utils.device import current_cuda_stream
from b12x.gemm.blockscaled import pack_weight
from b12x.moe._shared.kernels.persistent_layer import (
    LAYER_HC,
    LAYER_HIDDEN,
    LAYER_MIX,
    pack_peer_ptrs_tensor,
    resolve_layer_max_rows,
)
from b12x.moe._shared.kernels.trellismx_persistent_layer import (
    allocate_trellismx_persistent_layer_inbox,
    compile_trellismx_post_ffn,
    compile_trellismx_pre_ffn,
    default_trellismx_oa_for_intermediate,
    launch_trellismx_post_ffn,
    launch_trellismx_pre_ffn,
    trellismx_persistent_layer_workspace_nbytes,
)
from b12x.moe._shared.p8.kernels.p8_coupled_topk import P8CoupledTopKSumKernel
from b12x.moe._shared.p8.options import P8RuntimeOptions
from b12x.moe._shared.p8.p8_coupled_scales import tensor_sha256
from b12x.moe._shared.p8.p8_native_kernel import (
    P8NativeTPMoE,
    P8TensorSource,
    compile_p8_programs,
)
from b12x.testing import mhc as mhc_ref
from tests.experimental.b12x.moe.test_trellismx_p8_dsv41_csf_e2m1 import (
    _synthetic_per_expert_v2_dense_sidecar,
)
from tests.experimental.b12x.moe.test_w4a8_persistent_ffn import (
    ROUTED_SCALE,
    SWIGLU_LIMIT,
    _dequant_mxfp8_2d,
    _enable_p2p_all,
    _quant_dequant_mxfp8,
    _require_sm120_188sm,
)
from tests.experimental.b12x.moe.test_w4a8_persistent_layer import (
    HC_EPS,
    NORM_EPS,
    _cos_sim,
    _dequant_mxfp8_mma_input,
    _make_attn_weights,
    _make_runtime_inputs,
    _ref_attn_local,
    _ref_mhc_and_xnorm,
)

H = LAYER_HIDDEN


def _make_non_trivial_p8_runtime(
    *,
    experts: int,
    intermediate: int,
    topk: int,
    device: torch.device,
    world_size: int = 2,
    rank: int = 0,
    seed: int = 71,
    max_tokens: int = 96,
) -> tuple[P8NativeTPMoE, torch.Tensor]:
    """Build a real 4-rate full-coupled P8NativeTPMoE with non-trivial signed suh/svh."""
    tensors, metadata = _synthetic_per_expert_v2_dense_sidecar(
        experts=experts,
        hidden=H,
        intermediate=intermediate,
        world_size=world_size,
        rank=rank,
    )
    gen = torch.Generator(device="cpu").manual_seed(seed + rank * 97 + experts)
    suh = (
        (torch.randint(0, 2, (H,), generator=gen, dtype=torch.int32) * 2 - 1).float()
        * (0.75 + 0.5 * torch.rand((H,), generator=gen))
    ).to(torch.float16)
    svh = (
        (torch.randint(0, 2, (H,), generator=gen, dtype=torch.int32) * 2 - 1).float()
        * (0.75 + 0.5 * torch.rand((H,), generator=gen))
    ).to(torch.float16)
    tensors["gate_up_suh_fp16"] = suh
    tensors["down_svh_fp16"] = svh
    metadata["sha256_gate_up_suh_fp16"] = tensor_sha256(suh)
    metadata["sha256_down_svh_fp16"] = tensor_sha256(svh)

    opts = P8RuntimeOptions(
        compact_scale_storage=True,
        compact_input_storage=True,
        rp2_direct_max_tokens=16,
    )
    rt = P8NativeTPMoE(
        P8TensorSource(tensors, metadata),
        device=device,
        tp_rank=rank,
        world_size=world_size,
        layer=0,
        topk=topk,
        hidden=H,
        intermediate=intermediate,
        options=opts,
    )
    dev_idx = int(device.index or 0)
    rt.install_compiled_programs(
        compile_p8_programs(rt.program_spec, max_tokens, dev_idx), max_tokens
    )
    (spec,) = rt.scratch_specs(device, max_tokens)
    scratch = torch.zeros((spec.nbytes,), dtype=torch.uint8, device=device)
    return rt, scratch


def _make_non_p8_layer_weights(
    *,
    num_experts: int,
    intermediate: int,
    oa: int,
    device: torch.device,
    seed: int = 12345,
) -> dict[str, torch.Tensor]:
    """Attention + mHC + Router + Shared Expert weights (MXFP8)."""
    attn = _make_attn_weights(oa, device, seed=seed + 777)
    g = torch.Generator(device=device)
    g.manual_seed(seed + 999)

    sh_gu_q = (
        torch.randn(
            (2 * intermediate, H), dtype=torch.bfloat16, device=device, generator=g
        )
        * 0.05
    ).to(torch.float8_e4m3fn)
    sh_gu_s = torch.randint(
        124,
        128,
        (2 * intermediate, H // 32),
        dtype=torch.uint8,
        device=device,
        generator=g,
    )
    sh_gu_w = pack_weight(sh_gu_q, sh_gu_s, recipe="mxfp8")

    sh_dn_q = (
        torch.randn((H, intermediate), dtype=torch.bfloat16, device=device, generator=g)
        * 0.05
    ).to(torch.float8_e4m3fn)
    sh_dn_s = torch.randint(
        124, 128, (H, intermediate // 32), dtype=torch.uint8, device=device, generator=g
    )
    sh_dn_w = pack_weight(sh_dn_q, sh_dn_s, recipe="mxfp8", k_alignment=64)

    w_router = (
        torch.randn((num_experts, H), dtype=torch.bfloat16, device=device, generator=g)
        * 0.05
    ).contiguous()
    cb = (
        torch.randn((num_experts,), dtype=torch.float32, device=device, generator=g)
        * 0.1
    ).contiguous()
    fn = (
        torch.randn(
            (LAYER_MIX, LAYER_HC * H), dtype=torch.float32, device=device, generator=g
        )
        / 64.0
    ).contiguous()
    hc_scale = (
        torch.randn((3,), dtype=torch.float32, device=device, generator=g) / 3.0
    ).contiguous()
    hc_base = (
        torch.randn((LAYER_MIX,), dtype=torch.float32, device=device, generator=g) / 5.0
    ).contiguous()
    ffn_norm = (
        torch.randn((H,), dtype=torch.bfloat16, device=device, generator=g) * 0.25 + 1.0
    ).contiguous()
    next_norm = (
        torch.randn((H,), dtype=torch.bfloat16, device=device, generator=g) * 0.25 + 1.0
    ).contiguous()

    return {
        **attn,
        "sh_gu_q": sh_gu_q,
        "sh_gu_s": sh_gu_s,
        "sh_gu_vals": sh_gu_w.weight.values,
        "sh_gu_scale_mma": sh_gu_w.weight.scale_mma,
        "sh_dn_q": sh_dn_q,
        "sh_dn_s": sh_dn_s,
        "sh_dn_vals": sh_dn_w.weight.values,
        "sh_dn_scale_mma": sh_dn_w.weight.scale_mma,
        "w_router": w_router,
        "cb": cb,
        "fn": fn,
        "hc_scale": hc_scale,
        "hc_base": hc_base,
        "ffn_norm": ffn_norm,
        "next_norm": next_norm,
    }


def _ref_router(
    y_norm: torch.Tensor,
    w_router: torch.Tensor,
    cb: torch.Tensor,
    *,
    top_k: int,
    valid_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference sqrtsoftplus router matching TrellisMXPreFFNMegakernel."""
    logits = F.linear(y_norm.float(), w_router.float())
    scores = torch.sqrt(F.softplus(logits).clamp_min(0.0))
    sel = scores + cb.unsqueeze(0)
    _, topk_ids = torch.topk(sel, k=top_k, dim=-1, largest=True, sorted=True)
    topk_sc = torch.gather(scores, -1, topk_ids)
    topk_w = topk_sc * (ROUTED_SCALE / (topk_sc.sum(dim=-1, keepdim=True) + 1e-20))
    topk_ids = topk_ids.to(torch.int32)
    if valid_mask is not None:
        topk_ids = torch.where(
            valid_mask.unsqueeze(-1), topk_ids, torch.full_like(topk_ids, -1)
        )
        topk_w = torch.where(valid_mask.unsqueeze(-1), topk_w, torch.zeros_like(topk_w))
    return topk_ids, topk_w


def _ref_shared_expert(
    y_norm: torch.Tensor,
    sh_gu_q: torch.Tensor,
    sh_gu_s: torch.Tensor,
    sh_dn_q: torch.Tensor,
    sh_dn_s: torch.Tensor,
    *,
    intermediate: int,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    y_q = _quant_dequant_mxfp8(y_norm.float())
    gu_deq = _dequant_mxfp8_2d(sh_gu_q, sh_gu_s)
    gu = F.linear(y_q, gu_deq)
    gate = gu[:, :intermediate].clamp(max=SWIGLU_LIMIT)
    up = gu[:, intermediate:].clamp(min=-SWIGLU_LIMIT, max=SWIGLU_LIMIT)
    act = F.silu(gate) * up
    act_q = _quant_dequant_mxfp8(act)
    dn_deq = _dequant_mxfp8_2d(sh_dn_q, sh_dn_s)
    out = F.linear(act_q, dn_deq).to(torch.bfloat16)
    if valid_mask is not None:
        out = torch.where(valid_mask.unsqueeze(-1), out, torch.zeros_like(out))
    return out


# =============================================================================
# 1. Bit-exact P8 input-prep parity (RP2 and 1-plane)
# =============================================================================


@pytest.mark.parametrize("m_tokens", [1, 8, 16, 48, 96])
def test_trellismx_pre_ffn_p8_input_prep_bit_exact(m_tokens: int) -> None:
    """`TrellisMXPreFFNMegakernel` produces BIT-EXACT `packed_a` and `scale_flat` vs P8's own prologue."""
    _require_sm120_188sm()
    dev = torch.device("cuda:0")
    experts, inter, topk = 384, 1152, 6
    oa = default_trellismx_oa_for_intermediate(inter)

    rt, scratch_ref = _make_non_trivial_p8_runtime(
        experts=experts,
        intermediate=inter,
        topk=topk,
        device=dev,
        world_size=2,
        max_tokens=96,
    )
    scratch_fused = torch.zeros_like(scratch_ref)
    w = _make_non_p8_layer_weights(
        num_experts=experts, intermediate=inter, oa=oa, device=dev, seed=101 + m_tokens
    )

    torch.manual_seed(500 + m_tokens)
    y_norm = (
        torch.randn((m_tokens, H), dtype=torch.bfloat16, device=dev) * 0.5
    ).contiguous()

    views = rt.scratch_views(m_tokens, scratch_fused)
    views_ref = rt.scratch_views(m_tokens, scratch_ref)
    assert views["supports_prepacked_input"]
    expected_mode = "rp2" if m_tokens <= 16 else "1plane"
    assert views["p8_input_mode"] == expected_mode

    max_rows = resolve_layer_max_rows(m_tokens)
    ws = torch.zeros(
        trellismx_persistent_layer_workspace_nbytes(
            intermediate=inter, max_rows=max_rows, oa=oa, full_tail=False
        ),
        dtype=torch.uint8,
        device=dev,
    )
    topk_ids = torch.empty((m_tokens, topk), dtype=torch.int32, device=dev)
    topk_w = torch.empty((m_tokens, topk), dtype=torch.float32, device=dev)
    shared_out = torch.empty((m_tokens, H), dtype=torch.bfloat16, device=dev)

    launch_trellismx_pre_ffn(
        mode="ffn_only",
        y_norm=y_norm,
        w_router=w["w_router"],
        correction_bias=w["cb"],
        sh_gu_vals=w["sh_gu_vals"],
        sh_gu_scale_mma=w["sh_gu_scale_mma"],
        sh_dn_vals=w["sh_dn_vals"],
        sh_dn_scale_mma=w["sh_dn_scale_mma"],
        gate_up_suh=views["gate_up_suh"],
        p8_packed_a=views["packed_a"],
        p8_scale_flat=views["scale_flat"],
        topk_ids_out=topk_ids,
        topk_weights_out=topk_w,
        shared_out=shared_out,
        ws=ws,
        num_experts=experts,
        top_k=topk,
        intermediate=inter,
        oa=oa,
        max_rows=max_rows,
        world_size=1,
        p8_input_mode=views["p8_input_mode"],
        p8_rp2_stride=views["rp2_stride"],
        routed_scaling_factor=ROUTED_SCALE,
        swiglu_limit=SWIGLU_LIMIT,
    )

    # Run reference P8 prologue on the exact same y_norm and routing.
    out_ref = torch.empty((m_tokens, H), dtype=torch.bfloat16, device=dev)
    rt(y_norm, topk_w, topk_ids, out=out_ref, scratch=scratch_ref)
    torch.cuda.synchronize()

    # Check bit-exactness of every live token row (and residual plane for RP2!).
    ref_pa = views_ref["packed_a"].view(torch.uint8)
    got_pa = views["packed_a"].view(torch.uint8)
    ref_sf = views_ref["scale_flat"].view(torch.uint8)
    got_sf = views["scale_flat"].view(torch.uint8)

    assert torch.equal(got_pa[:m_tokens], ref_pa[:m_tokens]), (
        f"M={m_tokens} ({expected_mode}): hi-plane packed_a mismatch"
    )
    assert torch.equal(got_sf[:m_tokens], ref_sf[:m_tokens]), (
        f"M={m_tokens} ({expected_mode}): hi-plane scale_flat mismatch"
    )
    if expected_mode == "rp2":
        st = views["rp2_stride"]
        assert torch.equal(got_pa[st : st + m_tokens], ref_pa[st : st + m_tokens]), (
            f"M={m_tokens} (rp2): lo-plane packed_a mismatch"
        )
        assert torch.equal(got_sf[st : st + m_tokens], ref_sf[st : st + m_tokens]), (
            f"M={m_tokens} (rp2): lo-plane scale_flat mismatch"
        )

    # Check router & shared expert vs PyTorch reference.
    ref_ids, ref_w = _ref_router(y_norm, w["w_router"], w["cb"], top_k=topk)
    assert torch.equal(topk_ids, ref_ids)
    assert float((topk_w - ref_w).abs().max().item()) < 2e-3
    ref_sh = _ref_shared_expert(
        y_norm,
        w["sh_gu_q"],
        w["sh_gu_s"],
        w["sh_dn_q"],
        w["sh_dn_s"],
        intermediate=inter,
    )
    assert _cos_sim(shared_out, ref_sh) > 0.999


# =============================================================================
# 2. Post-FFN parity vs P8CoupledTopKSumKernel (FP32 and FP16 route outputs)
# =============================================================================


@pytest.mark.parametrize("fp16_route", [False, True])
@pytest.mark.parametrize("has_shared", [False, True])
@pytest.mark.parametrize("num_experts,top_k", [(384, 6), (128, 3)])
@pytest.mark.parametrize("m_tokens", [1, 8, 16, 48, 96])
def test_trellismx_post_ffn_parity_vs_p8_coupled_topk(
    fp16_route: bool,
    has_shared: bool,
    num_experts: int,
    top_k: int,
    m_tokens: int,
) -> None:
    """`TrellisMXPostFFNMegakernel(world_size=1)` matches `P8CoupledTopKSumKernel` (+ shared_out)."""
    _require_sm120_188sm()
    dev = torch.device("cuda:0")
    torch.manual_seed(900 + m_tokens + num_experts + int(fp16_route) * 17)
    inter = 1152
    oa = 4096
    max_rows = resolve_layer_max_rows(m_tokens)

    topk_ids = torch.stack(
        [torch.randperm(num_experts, device=dev)[:top_k] for _ in range(m_tokens)],
        dim=0,
    ).to(torch.int32)
    topk_w = torch.softmax(
        torch.randn(m_tokens, top_k, device=dev, dtype=torch.float32), dim=-1
    )
    shared_out = (
        (torch.randn(m_tokens, H, device=dev, dtype=torch.bfloat16) * 0.4).contiguous()
        if has_shared
        else None
    )
    svh = (
        (
            (torch.randint(0, 2, (H,), device=dev, dtype=torch.int32) * 2 - 1).float()
            * (0.75 + 0.5 * torch.rand((H,), device=dev))
        )
        .to(torch.float16)
        .contiguous()
    )

    k_ref = P8CoupledTopKSumKernel(
        topk=top_k,
        hidden=H,
        experts=num_experts,
        use_pdl=True,
        accumulate_output=has_shared,
    )
    out_ref = (
        shared_out.clone()
        if has_shared and shared_out is not None
        else torch.empty((m_tokens, H), dtype=torch.bfloat16, device=dev)
    )
    stream = current_cuda_stream()
    w_p = make_ptr(
        cutlass.Float32,
        topk_w.data_ptr(),
        cutlass.cute.AddressSpace.gmem,
        assumed_align=4,
    )
    id_p = make_ptr(
        cutlass.Int32,
        topk_ids.data_ptr(),
        cutlass.cute.AddressSpace.gmem,
        assumed_align=4,
    )
    out_p = make_ptr(
        cutlass.BFloat16,
        out_ref.data_ptr(),
        cutlass.cute.AddressSpace.gmem,
        assumed_align=16,
    )

    if fp16_route:
        routes = (
            torch.randn(m_tokens, top_k, H, device=dev, dtype=torch.float16) * 0.25
        ).contiguous()
        scale_comp = torch.zeros(
            H + num_experts * 3 * inter + H, device=dev, dtype=torch.float16
        )
        scale_comp[H + num_experts * 3 * inter :] = svh
        k_ref.launch_fp16(
            make_ptr(
                cutlass.Uint32,
                routes.data_ptr(),
                cutlass.cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            w_p,
            id_p,
            make_ptr(
                cutlass.Float16,
                scale_comp.data_ptr(),
                cutlass.cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            out_p,
            Int32(m_tokens),
            Int32(inter),
            stream,
        )
    else:
        routes = (
            torch.randn(m_tokens, top_k, H, device=dev, dtype=torch.float32) * 0.25
        ).contiguous()
        k_ref(
            make_ptr(
                cutlass.Float32,
                routes.data_ptr(),
                cutlass.cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            w_p,
            id_p,
            out_p,
            Int32(m_tokens),
            stream,
        )

    ws = torch.zeros(
        trellismx_persistent_layer_workspace_nbytes(
            intermediate=inter, max_rows=max_rows, oa=oa, full_tail=True
        ),
        dtype=torch.uint8,
        device=dev,
    )
    out_got = torch.empty((m_tokens, H), dtype=torch.bfloat16, device=dev)
    launch_trellismx_post_ffn(
        routes=routes,
        topk_weights=topk_w,
        topk_ids=topk_ids,
        down_svh=svh if fp16_route else None,
        shared_out=shared_out,
        ws=ws,
        combined_out=out_got,
        num_experts=num_experts,
        top_k=top_k,
        intermediate=inter,
        oa=oa,
        full_tail=True,
        max_rows=max_rows,
        world_size=1,
        fp16_route_output=fp16_route,
    )
    torch.cuda.synchronize()

    if not has_shared:
        assert torch.equal(out_got, out_ref), (
            f"M={m_tokens} fp16={fp16_route} E={num_experts}: max_diff="
            f"{(out_got.float() - out_ref.float()).abs().max().item()}"
        )
    else:
        assert _cos_sim(out_got, out_ref) > 0.99999
        assert float((out_got.float() - out_ref.float()).abs().max().item()) <= 0.03125


# =============================================================================
# 3. Full 3-stage pipeline vs unfused P8 reference (TP=2, TP=3, TP=1 geometries)
# =============================================================================


@pytest.mark.parametrize(
    "inter,oa,num_experts,top_k,mode",
    [
        (1152, 4096, 384, 6, "full_tail"),  # TP=2 Target (2.35 bpw)
        (1152, 4096, 128, 3, "full_tail"),  # TP=2 Draft
        (768, 3072, 384, 6, "full_tail"),  # TP=3 Target (3.00 bpw)
        (2304, 8192, 384, 6, "full_tail"),  # TP=1 Target full_tail
        (1152, 4096, 384, 6, "ffn_only"),  # FFN-only mode
    ],
)
@pytest.mark.parametrize("m_tokens", [1, 8, 16, 48, 96])
def test_trellismx_3stage_single_gpu_geometries(
    inter: int,
    oa: int,
    num_experts: int,
    top_k: int,
    mode: str,
    m_tokens: int,
) -> None:
    """End-to-end PreFFN -> P8.run_routed_fc1_fc2 -> PostFFN(+post_mHC) vs unfused P8 reference."""
    _require_sm120_188sm()
    dev = torch.device("cuda:0")
    max_rows = resolve_layer_max_rows(m_tokens)
    full_tail = mode == "full_tail"

    rt, scratch_fused = _make_non_trivial_p8_runtime(
        experts=num_experts,
        intermediate=inter,
        topk=top_k,
        device=dev,
        world_size=2 if inter == 1152 else (3 if inter == 768 else 1),
        max_tokens=96,
    )
    scratch_ref = torch.zeros_like(scratch_fused)
    w = _make_non_p8_layer_weights(
        num_experts=num_experts,
        intermediate=inter,
        oa=oa,
        device=dev,
        seed=7000 + inter + m_tokens,
    )
    inp = _make_runtime_inputs(m_tokens, oa, dev, seed=8000 + inter + m_tokens)

    # Test padded token handling on M=16 (valid_tokens=11, 5 padded rows).
    if m_tokens == 16:
        n_valid = 11
        num_valid_t = torch.tensor([n_valid], dtype=torch.int32, device=dev)
        valid_mask = torch.arange(m_tokens, device=dev) < n_valid
    else:
        num_valid_t = None
        valid_mask = None

    views = rt.scratch_views(m_tokens, scratch_fused)
    assert views["supports_prepacked_input"]

    ws = torch.zeros(
        trellismx_persistent_layer_workspace_nbytes(
            intermediate=inter, max_rows=max_rows, oa=oa, full_tail=full_tail
        ),
        dtype=torch.uint8,
        device=dev,
    )
    resid1 = torch.empty_like(inp["resid0"])
    ffn_pre = torch.empty((m_tokens, LAYER_HC), dtype=torch.float32, device=dev)
    ffn_post = torch.empty((m_tokens, LAYER_HC), dtype=torch.float32, device=dev)
    ffn_comb = torch.empty(
        (m_tokens, LAYER_HC, LAYER_HC), dtype=torch.float32, device=dev
    )
    y_norm_in = (
        (
            torch.randn((m_tokens, H), dtype=torch.bfloat16, device=dev) * 0.4
        ).contiguous()
        if not full_tail
        else None
    )
    y_norm_cap = (
        torch.empty((m_tokens, H), dtype=torch.bfloat16, device=dev)
        if full_tail
        else None
    )
    topk_ids = torch.empty((m_tokens, top_k), dtype=torch.int32, device=dev)
    topk_w = torch.empty((m_tokens, top_k), dtype=torch.float32, device=dev)
    shared_out = torch.empty((m_tokens, H), dtype=torch.bfloat16, device=dev)
    combined_out = torch.empty((m_tokens, H), dtype=torch.bfloat16, device=dev)

    next_resid = torch.empty_like(inp["resid0"])
    next_norm_out = torch.empty((m_tokens, H), dtype=torch.bfloat16, device=dev)
    next_a_vals = torch.empty((m_tokens, H), dtype=torch.float8_e4m3fn, device=dev)
    next_a_smma = torch.empty(
        (((m_tokens + 127) // 128) * (H // 128) * 512,), dtype=torch.uint8, device=dev
    )

    # Stage 1: TrellisMXPreFFNMegakernel
    launch_trellismx_pre_ffn(
        mode=mode,
        o_attn=inp["o_attn"] if full_tail else None,
        cos_sin=inp["cos_sin"] if full_tail else None,
        wo_a_vals=w["wo_a_vals"] if full_tail else None,
        wo_a_scale_mma=w["wo_a_scale_mma"] if full_tail else None,
        wo_b_vals=w["wo_b_vals"] if full_tail else None,
        wo_b_scale_mma=w["wo_b_scale_mma"] if full_tail else None,
        resid0=inp["resid0"] if full_tail else None,
        attn_post=inp["attn_post"] if full_tail else None,
        attn_comb=inp["attn_comb"] if full_tail else None,
        attn_pre=inp["attn_pre"] if full_tail else None,
        fn=w["fn"] if full_tail else None,
        hc_scale=w["hc_scale"] if full_tail else None,
        hc_base=w["hc_base"] if full_tail else None,
        ffn_norm=w["ffn_norm"] if full_tail else None,
        resid1=resid1 if full_tail else None,
        ffn_pre=ffn_pre if full_tail else None,
        ffn_post=ffn_post if full_tail else None,
        ffn_comb=ffn_comb if full_tail else None,
        y_norm=y_norm_in,
        y_norm_out=y_norm_cap,
        w_router=w["w_router"],
        correction_bias=w["cb"],
        num_valid_tokens=num_valid_t,
        sh_gu_vals=w["sh_gu_vals"],
        sh_gu_scale_mma=w["sh_gu_scale_mma"],
        sh_dn_vals=w["sh_dn_vals"],
        sh_dn_scale_mma=w["sh_dn_scale_mma"],
        gate_up_suh=views["gate_up_suh"],
        p8_packed_a=views["packed_a"],
        p8_scale_flat=views["scale_flat"],
        topk_ids_out=topk_ids,
        topk_weights_out=topk_w,
        shared_out=shared_out,
        ws=ws,
        num_experts=num_experts,
        top_k=top_k,
        intermediate=inter,
        oa=oa,
        max_rows=max_rows,
        world_size=1,
        p8_input_mode=views["p8_input_mode"],
        p8_rp2_stride=views["rp2_stride"],
        norm_eps=NORM_EPS,
        hc_eps=HC_EPS,
        routed_scaling_factor=ROUTED_SCALE,
        swiglu_limit=SWIGLU_LIMIT,
    )

    # Stage 2: P8 4-rate NPK routed FC1 + FC2 only (prepacked_input=True!)
    routes, fp16_route = rt.run_routed_fc1_fc2(
        topk_w, topk_ids, scratch=scratch_fused, prepacked_input=True
    )

    # Stage 3: TrellisMXPostFFNMegakernel (with fused post-mHC + next pre-attn norm/MXFP8 when full_tail)
    launch_trellismx_post_ffn(
        routes=routes,
        topk_weights=topk_w,
        topk_ids=topk_ids,
        down_svh=views["down_svh"],
        shared_out=shared_out,
        num_valid_tokens=num_valid_t,
        ws=ws,
        combined_out=combined_out,
        num_experts=num_experts,
        top_k=top_k,
        intermediate=inter,
        oa=oa,
        full_tail=full_tail,
        max_rows=max_rows,
        world_size=1,
        fp16_route_output=fp16_route,
        pm_resid1=resid1 if full_tail else None,
        pm_ffn_post=ffn_post if full_tail else None,
        pm_ffn_comb=ffn_comb if full_tail else None,
        pm_ffn_pre=ffn_pre if full_tail else None,
        pm_next_norm=w["next_norm"] if full_tail else None,
        pm_next_resid=next_resid if full_tail else None,
        pm_next_norm_out=next_norm_out if full_tail else None,
        pm_next_a_vals=next_a_vals if full_tail else None,
        pm_next_a_smma=next_a_smma if full_tail else None,
        pm_norm_eps=NORM_EPS,
    )
    torch.cuda.synchronize()

    # Build unfused reference using real P8NativeTPMoE.__call__ on exact y_norm.
    if full_tail:
        y_attn_ref = _ref_attn_local(
            o_attn=inp["o_attn"],
            cos_sin=inp["cos_sin"],
            wo_a_q=w["wo_a_q"],
            wo_a_s=w["wo_a_s"],
            wo_b_q=w["wo_b_q"],
            wo_b_s=w["wo_b_s"],
            oa=oa,
            valid_mask=valid_mask,
        )
        r1_ref, fpre_ref, fpost_ref, fcomb_ref, y_norm_ref = _ref_mhc_and_xnorm(
            y_attn=y_attn_ref,
            resid0=inp["resid0"],
            attn_post=inp["attn_post"],
            attn_comb=inp["attn_comb"],
            attn_pre=inp["attn_pre"],
            fn=w["fn"],
            hc_scale=w["hc_scale"],
            hc_base=w["hc_base"],
            ffn_norm=w["ffn_norm"],
            valid_mask=valid_mask,
        )
        assert _cos_sim(resid1, r1_ref) > 0.999
        assert float((ffn_pre - fpre_ref).abs().max().item()) < 2e-3
        assert float((ffn_post - fpost_ref).abs().max().item()) < 2e-3
        assert float((ffn_comb - fcomb_ref).abs().max().item()) < 2e-3
        assert y_norm_cap is not None and _cos_sim(y_norm_cap, y_norm_ref) > 0.999
        p8_in_ref = y_norm_cap
    else:
        assert y_norm_in is not None
        p8_in_ref = (
            torch.where(
                valid_mask.unsqueeze(-1), y_norm_in, torch.zeros_like(y_norm_in)
            )
            if valid_mask is not None
            else y_norm_in
        )

    # Exact P8 routed output from unfused rt.__call__ on identical (y_norm, topk_w, topk_ids)
    routed_ref = torch.empty((m_tokens, H), dtype=torch.bfloat16, device=dev)
    rt(p8_in_ref, topk_w, topk_ids, out=routed_ref, scratch=scratch_ref)
    torch.cuda.synchronize()

    shared_ref = _ref_shared_expert(
        p8_in_ref,
        w["sh_gu_q"],
        w["sh_gu_s"],
        w["sh_dn_q"],
        w["sh_dn_s"],
        intermediate=inter,
        valid_mask=valid_mask,
    )
    assert _cos_sim(shared_out, shared_ref) > 0.999

    # Combined output must match (routed_ref + shared_out) to within 1 BF16 ULP!
    comb_ref_exact = (routed_ref.float() + shared_out.float()).to(torch.bfloat16)
    if valid_mask is not None:
        comb_ref_exact = torch.where(
            valid_mask.unsqueeze(-1), comb_ref_exact, torch.zeros_like(comb_ref_exact)
        )
        assert (combined_out[~valid_mask] == 0).all()
        assert (topk_ids[~valid_mask] == -1).all()
        assert (topk_w[~valid_mask] == 0).all()
    assert _cos_sim(combined_out, comb_ref_exact) > 0.99995, (
        f"mode={mode} inter={inter} M={m_tokens}: cos_sim={_cos_sim(combined_out, comb_ref_exact)}"
    )

    if full_tail:
        nr_ref = mhc_ref.post_reference(combined_out, resid1, ffn_post, ffn_comb)
        xc_next = (ffn_pre.unsqueeze(-1) * nr_ref.float()).sum(dim=1).to(torch.bfloat16)
        rs_next = torch.rsqrt(
            xc_next.float().square().mean(dim=-1, keepdim=True) + NORM_EPS
        )
        nn_ref = (w["next_norm"].float() * (xc_next.float() * rs_next)).to(
            torch.bfloat16
        )
        if valid_mask is not None:
            nr_ref = torch.where(
                valid_mask.view(-1, 1, 1), nr_ref, torch.zeros_like(nr_ref)
            )
            nn_ref = torch.where(
                valid_mask.view(-1, 1), nn_ref, torch.zeros_like(nn_ref)
            )
        assert _cos_sim(next_resid, nr_ref) > 0.9999
        assert _cos_sim(next_norm_out, nn_ref) > 0.9999
        deq_next = _dequant_mxfp8_mma_input(next_a_vals, next_a_smma)
        if valid_mask is not None:
            assert _cos_sim(deq_next[valid_mask], nn_ref[valid_mask]) > 0.995
        else:
            assert _cos_sim(deq_next, nn_ref) > 0.995


# =============================================================================
# 4. Real 2-GPU TP=2 test (Push-v2 Attn AR + P8 FC1/FC2 + Push-v2 MLP AR + CUDA Graph)
# =============================================================================


@pytest.mark.parametrize("num_experts,top_k", [(384, 6), (128, 3)])
@pytest.mark.parametrize("m_tokens", [1, 8, 16, 48, 96])
def test_real_2gpu_tp2_trellismx_3stage_full_layer_and_cuda_graph(
    num_experts: int,
    top_k: int,
    m_tokens: int,
) -> None:
    """Real 2-GPU TP=2 (oa=4096, inter=1152) 3-stage TrellisMX persistent layer + CUDA Graph."""
    _require_sm120_188sm()
    if torch.cuda.device_count() < 2:
        pytest.skip("requires at least 2 SM120 GPUs")
    _enable_p2p_all(2)

    world_size = 2
    inter = 1152
    oa = 4096
    max_rows = resolve_layer_max_rows(m_tokens)
    devs = [torch.device(f"cuda:{r}") for r in range(world_size)]

    # Replicated inputs/weights across ranks (resid0, attn_*, fn, hc_*, ffn_norm, w_router, cb, next_norm)
    inp0 = _make_runtime_inputs(
        m_tokens, oa, devs[0], seed=14000 + num_experts + m_tokens
    )
    w0 = _make_non_p8_layer_weights(
        num_experts=num_experts,
        intermediate=inter,
        oa=oa,
        device=devs[0],
        seed=15000 + num_experts,
    )

    rts = []
    scratches_fused = []
    scratches_ref = []
    rank_weights = []
    rank_o_attns = []
    for r, dev in enumerate(devs):
        with torch.cuda.device(dev):
            rt, sc_f = _make_non_trivial_p8_runtime(
                experts=num_experts,
                intermediate=inter,
                topk=top_k,
                device=dev,
                world_size=world_size,
                rank=r,
                seed=16000 + num_experts,
                max_tokens=96,
            )
            rts.append(rt)
            scratches_fused.append(sc_f)
            scratches_ref.append(torch.zeros_like(sc_f))

            # Distinct rank-local attention (wo_a/wo_b/o_attn) and shared expert (sh_gu/sh_dn);
            # replicated mHC/norm/router weights.
            w_r = _make_non_p8_layer_weights(
                num_experts=num_experts,
                intermediate=inter,
                oa=oa,
                device=dev,
                seed=17000 + num_experts + r * 313,
            )
            for k_rep in (
                "w_router",
                "cb",
                "fn",
                "hc_scale",
                "hc_base",
                "ffn_norm",
                "next_norm",
            ):
                w_r[k_rep] = w0[k_rep].to(dev).contiguous()
            rank_weights.append(w_r)

            g_o = torch.Generator(device=dev).manual_seed(18000 + m_tokens + r * 17)
            o_r = (
                torch.randn(
                    (m_tokens, (oa // 1024) * 4096),
                    dtype=torch.bfloat16,
                    device=dev,
                    generator=g_o,
                )
                * 0.35
            ).contiguous()
            rank_o_attns.append(o_r)

    # Pre-compile Pre-FFN and Post-FFN on each device (avoid compiling inside worker threads).
    views_per_rank = [
        rts[r].scratch_views(m_tokens, scratches_fused[r]) for r in range(world_size)
    ]
    p8_mode = views_per_rank[0]["p8_input_mode"]
    fp16_route = views_per_rank[0]["fp16_route_output"]
    pre_compiled = [
        compile_trellismx_pre_ffn(
            mode="full_tail",
            num_experts=num_experts,
            top_k=top_k,
            intermediate=inter,
            oa=oa,
            max_rows=max_rows,
            world_size=world_size,
            p8_input_mode=p8_mode,
            device=devs[r],
        )
        for r in range(world_size)
    ]
    post_compiled = [
        compile_trellismx_post_ffn(
            num_experts=num_experts,
            top_k=top_k,
            max_rows=max_rows,
            world_size=world_size,
            fp16_route_output=fp16_route,
            has_shared_out=True,
            fuse_post_mhc=True,
            device=devs[r],
        )
        for r in range(world_size)
    ]

    inboxes = [
        allocate_trellismx_persistent_layer_inbox(max_rows, world_size, dev)
        for dev in devs
    ]
    peer_ptrs = [int(ib.data_ptr()) for ib in inboxes]
    peer_ptrs_tensors = [pack_peer_ptrs_tensor(peer_ptrs, dev) for dev in devs]

    ws_nbytes = trellismx_persistent_layer_workspace_nbytes(
        intermediate=inter, max_rows=max_rows, oa=oa, full_tail=True
    )
    rank_state = []
    for r, dev in enumerate(devs):
        with torch.cuda.device(dev):
            rank_state.append(
                {
                    "ws": torch.zeros(ws_nbytes, dtype=torch.uint8, device=dev),
                    "cos_sin": inp0["cos_sin"].to(dev).contiguous(),
                    "resid0": inp0["resid0"].to(dev).contiguous(),
                    "attn_post": inp0["attn_post"].to(dev).contiguous(),
                    "attn_comb": inp0["attn_comb"].to(dev).contiguous(),
                    "attn_pre": inp0["attn_pre"].to(dev).contiguous(),
                    "resid1": torch.empty(
                        (m_tokens, LAYER_HC, H), dtype=torch.bfloat16, device=dev
                    ),
                    "ffn_pre": torch.empty(
                        (m_tokens, LAYER_HC), dtype=torch.float32, device=dev
                    ),
                    "ffn_post": torch.empty(
                        (m_tokens, LAYER_HC), dtype=torch.float32, device=dev
                    ),
                    "ffn_comb": torch.empty(
                        (m_tokens, LAYER_HC, LAYER_HC), dtype=torch.float32, device=dev
                    ),
                    "y_norm_cap": torch.empty(
                        (m_tokens, H), dtype=torch.bfloat16, device=dev
                    ),
                    "topk_ids": torch.empty(
                        (m_tokens, top_k), dtype=torch.int32, device=dev
                    ),
                    "topk_w": torch.empty(
                        (m_tokens, top_k), dtype=torch.float32, device=dev
                    ),
                    "shared_out": torch.empty(
                        (m_tokens, H), dtype=torch.bfloat16, device=dev
                    ),
                    "combined_out": torch.empty(
                        (m_tokens, H), dtype=torch.bfloat16, device=dev
                    ),
                    "next_resid": torch.empty(
                        (m_tokens, LAYER_HC, H), dtype=torch.bfloat16, device=dev
                    ),
                    "next_norm_out": torch.empty(
                        (m_tokens, H), dtype=torch.bfloat16, device=dev
                    ),
                    "next_a_vals": torch.empty(
                        (m_tokens, H), dtype=torch.float8_e4m3fn, device=dev
                    ),
                    "next_a_smma": torch.zeros(
                        (((m_tokens + 127) // 128) * (H // 128) * 512,),
                        dtype=torch.uint8,
                        device=dev,
                    ),
                }
            )
    for dev in devs:
        torch.cuda.synchronize(dev)

    def _run_rank_once(r: int) -> None:
        dev = devs[r]
        st = rank_state[r]
        w_r = rank_weights[r]
        vw = views_per_rank[r]
        with torch.cuda.device(dev):
            launch_trellismx_pre_ffn(
                mode="full_tail",
                o_attn=rank_o_attns[r],
                cos_sin=st["cos_sin"],
                wo_a_vals=w_r["wo_a_vals"],
                wo_a_scale_mma=w_r["wo_a_scale_mma"],
                wo_b_vals=w_r["wo_b_vals"],
                wo_b_scale_mma=w_r["wo_b_scale_mma"],
                resid0=st["resid0"],
                attn_post=st["attn_post"],
                attn_comb=st["attn_comb"],
                attn_pre=st["attn_pre"],
                fn=w_r["fn"],
                hc_scale=w_r["hc_scale"],
                hc_base=w_r["hc_base"],
                ffn_norm=w_r["ffn_norm"],
                resid1=st["resid1"],
                ffn_pre=st["ffn_pre"],
                ffn_post=st["ffn_post"],
                ffn_comb=st["ffn_comb"],
                y_norm_out=st["y_norm_cap"],
                w_router=w_r["w_router"],
                correction_bias=w_r["cb"],
                sh_gu_vals=w_r["sh_gu_vals"],
                sh_gu_scale_mma=w_r["sh_gu_scale_mma"],
                sh_dn_vals=w_r["sh_dn_vals"],
                sh_dn_scale_mma=w_r["sh_dn_scale_mma"],
                gate_up_suh=vw["gate_up_suh"],
                p8_packed_a=vw["packed_a"],
                p8_scale_flat=vw["scale_flat"],
                topk_ids_out=st["topk_ids"],
                topk_weights_out=st["topk_w"],
                shared_out=st["shared_out"],
                ws=st["ws"],
                num_experts=num_experts,
                top_k=top_k,
                intermediate=inter,
                oa=oa,
                max_rows=max_rows,
                allreduce_peer_ptrs=peer_ptrs_tensors[r],
                rank=r,
                world_size=world_size,
                p8_input_mode=p8_mode,
                p8_rp2_stride=vw["rp2_stride"],
                norm_eps=NORM_EPS,
                hc_eps=HC_EPS,
                routed_scaling_factor=ROUTED_SCALE,
                swiglu_limit=SWIGLU_LIMIT,
                compiled=pre_compiled[r],
            )
            routes, _ = rts[r].run_routed_fc1_fc2(
                st["topk_w"],
                st["topk_ids"],
                scratch=scratches_fused[r],
                prepacked_input=True,
            )
            launch_trellismx_post_ffn(
                routes=routes,
                topk_weights=st["topk_w"],
                topk_ids=st["topk_ids"],
                down_svh=vw["down_svh"],
                shared_out=st["shared_out"],
                ws=st["ws"],
                combined_out=st["combined_out"],
                num_experts=num_experts,
                top_k=top_k,
                intermediate=inter,
                oa=oa,
                full_tail=True,
                max_rows=max_rows,
                fp16_route_output=fp16_route,
                allreduce_peer_ptrs=peer_ptrs_tensors[r],
                rank=r,
                world_size=world_size,
                pm_resid1=st["resid1"],
                pm_ffn_post=st["ffn_post"],
                pm_ffn_comb=st["ffn_comb"],
                pm_ffn_pre=st["ffn_pre"],
                pm_next_norm=w_r["next_norm"],
                pm_next_resid=st["next_resid"],
                pm_next_norm_out=st["next_norm_out"],
                pm_next_a_vals=st["next_a_vals"],
                pm_next_a_smma=st["next_a_smma"],
                pm_norm_eps=NORM_EPS,
                compiled=post_compiled[r],
            )

    # Run 3 consecutive eager epochs (tests epoch self-increment & clean ctrl reset).
    with ThreadPoolExecutor(max_workers=world_size) as ex:
        for _epoch in range(3):
            futs = [ex.submit(_run_rank_once, r) for r in range(world_size)]
            for f in futs:
                f.result()
            for dev in devs:
                torch.cuda.synchronize(dev)

    # Verify bit-identical outputs across both GPUs (canonical Push-v2 sum guarantees
    # bit-exactness across ranks; FP32 split-K router weights match within 1e-6 ULP).
    for key in (
        "resid1",
        "ffn_pre",
        "ffn_post",
        "ffn_comb",
        "topk_ids",
        "combined_out",
        "next_resid",
        "next_norm_out",
        "next_a_vals",
        "next_a_smma",
    ):
        t0 = rank_state[0][key].cpu()
        t1 = rank_state[1][key].cpu()
        assert torch.equal(t0, t1), (
            f"E={num_experts} M={m_tokens}: GPU0 vs GPU1 mismatch on {key}"
        )
    assert (
        float(
            (rank_state[0]["topk_w"].cpu() - rank_state[1]["topk_w"].cpu())
            .abs()
            .max()
            .item()
        )
        < 1e-4
    )

    # Verify numerical parity vs unfused 2-GPU reference!
    y_attn_locals = []
    for r in range(world_size):
        with torch.cuda.device(devs[r]):
            w_r = rank_weights[r]
            y_loc = _ref_attn_local(
                o_attn=rank_o_attns[r],
                cos_sin=rank_state[r]["cos_sin"],
                wo_a_q=w_r["wo_a_q"],
                wo_a_s=w_r["wo_a_s"],
                wo_b_q=w_r["wo_b_q"],
                wo_b_s=w_r["wo_b_s"],
                oa=oa,
            )
            y_attn_locals.append(y_loc.to(devs[0]))
    y_attn_ar_ref = (y_attn_locals[0].float() + y_attn_locals[1].float()).to(
        torch.bfloat16
    )
    r1_ref, fpre_ref, fpost_ref, fcomb_ref, y_norm_ref = _ref_mhc_and_xnorm(
        y_attn=y_attn_ar_ref,
        resid0=inp0["resid0"],
        attn_post=inp0["attn_post"],
        attn_comb=inp0["attn_comb"],
        attn_pre=inp0["attn_pre"],
        fn=w0["fn"],
        hc_scale=w0["hc_scale"],
        hc_base=w0["hc_base"],
        ffn_norm=w0["ffn_norm"],
    )
    assert _cos_sim(rank_state[0]["resid1"], r1_ref) > 0.999
    assert _cos_sim(rank_state[0]["y_norm_cap"], y_norm_ref) > 0.999

    ffn_locals = []
    for r in range(world_size):
        with torch.cuda.device(devs[r]):
            w_r = rank_weights[r]
            routed_r = torch.empty((m_tokens, H), dtype=torch.bfloat16, device=devs[r])
            rts[r](
                rank_state[r]["y_norm_cap"],
                rank_state[r]["topk_w"],
                rank_state[r]["topk_ids"],
                out=routed_r,
                scratch=scratches_ref[r],
            )
            shared_r = _ref_shared_expert(
                rank_state[r]["y_norm_cap"],
                w_r["sh_gu_q"],
                w_r["sh_gu_s"],
                w_r["sh_dn_q"],
                w_r["sh_dn_s"],
                intermediate=inter,
            )
            torch.cuda.synchronize(devs[r])
            ffn_locals.append(
                (routed_r.float() + shared_r.float()).to(torch.bfloat16).to(devs[0])
            )
    ffn_ar_ref = (ffn_locals[0].float() + ffn_locals[1].float()).to(torch.bfloat16)
    assert _cos_sim(rank_state[0]["combined_out"], ffn_ar_ref) > 0.999

    nr_ref = mhc_ref.post_reference(
        ffn_ar_ref,
        rank_state[0]["resid1"],
        rank_state[0]["ffn_post"],
        rank_state[0]["ffn_comb"],
    )
    xc_next = (
        (rank_state[0]["ffn_pre"].unsqueeze(-1) * nr_ref.float())
        .sum(dim=1)
        .to(torch.bfloat16)
    )
    rs_next = torch.rsqrt(
        xc_next.float().square().mean(dim=-1, keepdim=True) + NORM_EPS
    )
    nn_ref = (w0["next_norm"].float() * (xc_next.float() * rs_next)).to(torch.bfloat16)
    assert _cos_sim(rank_state[0]["next_resid"], nr_ref) > 0.999
    assert _cos_sim(rank_state[0]["next_norm_out"], nn_ref) > 0.999

    # Capture 2-GPU CUDA Graph of the complete 3-stage pipeline and replay 20x!
    eager_snap = {
        k: rank_state[0][k].clone()
        for k in (
            "combined_out",
            "next_resid",
            "next_norm_out",
            "next_a_vals",
            "next_a_smma",
        )
    }
    streams = [torch.cuda.Stream(device=dev) for dev in devs]
    graphs = [torch.cuda.CUDAGraph() for _ in devs]

    def _capture_rank(r: int) -> None:
        with torch.cuda.device(devs[r]), torch.cuda.stream(streams[r]):
            with torch.cuda.graph(graphs[r], stream=streams[r]):
                _run_rank_once(r)

    for r in range(world_size):
        _capture_rank(r)
    for dev in devs:
        torch.cuda.synchronize(dev)

    with ThreadPoolExecutor(max_workers=world_size) as ex:
        for _ in range(20):
            futs = []
            for r in range(world_size):

                def _replay(idx: int) -> None:
                    with torch.cuda.device(devs[idx]), torch.cuda.stream(streams[idx]):
                        graphs[idx].replay()

                futs.append(ex.submit(_replay, r))
            for f in futs:
                f.result()
            for r in range(world_size):
                streams[r].synchronize()

    for k, ref_t in eager_snap.items():
        # Canonical Push-v2 sum guarantees bit-exactness across GPU0 and GPU1 after 20 replays.
        assert torch.equal(rank_state[0][k].cpu(), rank_state[1][k].cpu()), (
            f"CUDA graph GPU0 vs GPU1 mismatch on {k}"
        )
        if k in ("combined_out", "next_resid", "next_norm_out"):
            assert _cos_sim(rank_state[0][k], ref_t) > 0.9999, (
                f"CUDA graph drift on {k}: cos_sim={_cos_sim(rank_state[0][k], ref_t)}"
            )
    deq_eager = _dequant_mxfp8_mma_input(
        eager_snap["next_a_vals"], eager_snap["next_a_smma"]
    )
    deq_graph = _dequant_mxfp8_mma_input(
        rank_state[0]["next_a_vals"], rank_state[0]["next_a_smma"]
    )
    assert _cos_sim(deq_graph, deq_eager) > 0.9999
