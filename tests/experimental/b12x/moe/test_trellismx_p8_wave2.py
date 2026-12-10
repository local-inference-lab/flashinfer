"""SM120 GPU verification tests for Wave 2 P8 + CSF upgrades:
1. Dynamic `reserve_sms` / SKU-portable grid sizing across RP2, M16 1-plane, and M64 prefill.
2. SM120 PDL enabled on P8 prefill/grouped paths.
3. Branchless `selp` + predicated store in `CsfInlineReader(branchless=True).expand_compressed()`.
4. `P8CoupledTopKSumKernel(accumulate_output=True)` and end-to-end `skip_zero_scatter=True`.
"""

from __future__ import annotations

import pytest
import torch

import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import Int32, Int64
from cutlass.cute.runtime import make_ptr

from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile
from b12x._lib.intrinsics.atomics import ld_shared_u32
from b12x._lib.intrinsics.memory import st_global_u32
from b12x._lib.quant.csf_blocks import Nvfp4CompactBlockPlane
from b12x._lib.quant.csf_inline import CsfInlineReader
from b12x._lib.utils.device import current_cuda_stream
from b12x.moe._shared.p8.kernels.p8_coupled_topk import P8CoupledTopKSumKernel
from b12x.moe._shared.p8.options import P8RuntimeOptions
from b12x.moe._shared.p8.p8_native_kernel import (
    P8NativeTPMoE,
    P8TensorSource,
    compile_p8_programs,
)
from b12x.moe._shared.p8.rates import pack_row_base_csf_to_block_payload
from tests.experimental.b12x.moe.test_trellismx_p8_dsv41_csf_e2m1 import (
    _encode_row_base_csf,
    _synthetic_per_expert_v2_dense_sidecar,
)


def _require_sm120() -> torch.device:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12:
        pytest.skip("SM120 GPU required")
    return torch.device("cuda")


class _CsfExpandBenchKernel:
    def __init__(self, geom: tuple[int, ...], *, branchless: bool):
        self.reader = CsfInlineReader(geom, branchless=branchless)
        self.sections = self.reader.plane.sections
        self.groups_per_sec = self.reader.plane.storage.groups
        self.cg = self.reader.plane.storage.column_groups
        self.sec_rows = self.reader.plane.rows

    @cute.kernel
    def kernel(self, storage: cute.Pointer, out: cute.Pointer):
        tid, _, _ = cute.arch.thread_idx()
        bid_g, bid_e, _ = cute.arch.block_idx()
        smem = cute.arch.alloc_smem(cutlass.Uint8, 512, alignment=16)
        group = Int32(bid_g)
        expert = Int32(bid_e)
        self.reader.stage_compressed(storage, expert, group, smem, Int32(tid))
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(0)
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_warp()
        self.reader.expand_compressed(storage, group, smem, Int32(tid))
        sec = group // Int32(self.groups_per_sec)
        sg = group % Int32(self.groups_per_sec)
        rg = sg // Int32(self.cg)
        c = sg % Int32(self.cg)
        out_u32 = cute.recast_ptr(out, dtype=cutlass.Uint32)
        smem_addr = smem.toint().to(Int32)
        for q in cutlass.range_constexpr(4):
            row_in_tile = Int32(tid) * Int32(4) + Int32(q)
            w = ld_shared_u32(smem_addr + row_in_tile * Int32(4))
            dst_idx = (
                (Int64(expert) * Int64(self.sections) + Int64(sec))
                * Int64(self.sec_rows)
                + Int64(rg * Int32(128) + row_in_tile)
            ) * Int64(self.cg) + Int64(c)
            st_global_u32((out_u32 + dst_idx).toint(), w)

    @cute.jit
    def __call__(
        self,
        storage: cute.Pointer,
        out: cute.Pointer,
        n_groups: Int32,
        n_experts: Int32,
        stream,
    ):
        self.kernel(storage, out).launch(
            grid=(n_groups, n_experts, 1), block=(32, 1, 1), stream=stream
        )


def test_csf_inline_branchless_expand_compressed_bit_exact() -> None:
    """Branchless `_fast_1bit_d3` `expand_compressed()` matches scalar path bit-for-bit across exception counts."""
    dev = _require_sm120()
    rows, cols, experts = (
        256,
        36,
        2,
    )  # destination=3, 128x4 groups = 2 * 9 = 18 groups/expert
    torch.manual_seed(2026)
    base = torch.full((experts, rows, cols), 120, dtype=torch.uint8)
    delta = torch.randint(0, 2, (experts, rows, cols), dtype=torch.uint8)
    planes = base + delta

    # Inject explicit exception densities per 128x4 group: 0, 1, 7, 15, 31, 32, 33, 48, 63
    exc_counts = [0, 1, 7, 15, 31, 32, 33, 48, 63]
    for e in range(experts):
        for rg in range(rows // 128):
            for cg_i, n_exc in enumerate(exc_counts):
                for idx in range(n_exc):
                    r = rg * 128 + (idx * 2) % 128
                    c = cg_i * 4 + (idx % 4)
                    planes[e, r, c] = (128 + ((idx + e + rg) % 30)) & 0xFF

    row_base, bitplane, exceptions, exc_index = _encode_row_base_csf(planes)
    payload = pack_row_base_csf_to_block_payload(
        row_base,
        bitplane,
        exceptions,
        exc_index,
        experts=experts,
        rows=rows,
        columns=cols,
        group_rows=rows,
        device=dev,
    )
    plane = Nvfp4CompactBlockPlane(payload, layout=0)
    reader_bl = CsfInlineReader(plane.geometry, branchless=True)
    assert reader_bl._fast_1bit_d3
    n_groups = reader_bl.plane.storage.groups * reader_bl.plane.sections

    dummy_p = make_ptr(cutlass.Uint8, 16, cute.AddressSpace.gmem, assumed_align=16)
    prog_ref = b12x_compile(
        _CsfExpandBenchKernel(plane.geometry, branchless=False),
        dummy_p,
        dummy_p,
        Int32(n_groups),
        Int32(experts),
        current_cuda_stream(),
        compile_spec=KernelCompileSpec.from_key(
            "test.csf_wave2_expand", 1, (plane.geometry, False)
        ),
    )
    prog_bl = b12x_compile(
        _CsfExpandBenchKernel(plane.geometry, branchless=True),
        dummy_p,
        dummy_p,
        Int32(n_groups),
        Int32(experts),
        current_cuda_stream(),
        compile_spec=KernelCompileSpec.from_key(
            "test.csf_wave2_expand", 1, (plane.geometry, True)
        ),
    )

    out_ref = torch.full((experts, rows, cols), 0xA5, dtype=torch.uint8, device=dev)
    out_bl = torch.full((experts, rows, cols), 0x5A, dtype=torch.uint8, device=dev)
    src_p = make_ptr(
        cutlass.Uint8,
        payload.storage.data_ptr(),
        cute.AddressSpace.gmem,
        assumed_align=16,
    )
    prog_ref(
        src_p,
        make_ptr(
            cutlass.Uint8, out_ref.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
        ),
        Int32(n_groups),
        Int32(experts),
        current_cuda_stream(),
    )
    prog_bl(
        src_p,
        make_ptr(
            cutlass.Uint8, out_bl.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
        ),
        Int32(n_groups),
        Int32(experts),
        current_cuda_stream(),
    )
    torch.cuda.synchronize()

    expected = planes.to(dev)
    assert torch.equal(out_ref, expected)
    assert torch.equal(out_bl, expected)
    assert torch.equal(out_bl, out_ref)


@pytest.mark.parametrize("mode", ["fp32", "fp32_strip", "fp16", "fp16_strip"])
def test_p8_coupled_topk_accumulate_output_modes(mode: str) -> None:
    """`P8CoupledTopKSumKernel(accumulate_output=True)` adds to pre-initialized BF16 output."""
    dev = _require_sm120()
    torch.manual_seed(303)
    m, topk, hidden, experts, inter = 8, 6, 5120, 64, 256
    weights = torch.rand(m, topk, device=dev, dtype=torch.float32) * 0.5 + 0.1
    topk_ids = torch.randint(0, experts, (m, topk), device=dev, dtype=torch.int32)
    addend = (
        torch.randn(m, hidden, device=dev, dtype=torch.bfloat16) * 0.5
    ).contiguous()

    k_plain = P8CoupledTopKSumKernel(
        topk=topk, hidden=hidden, experts=experts, use_pdl=True, accumulate_output=False
    )
    k_accum = P8CoupledTopKSumKernel(
        topk=topk, hidden=hidden, experts=experts, use_pdl=True, accumulate_output=True
    )

    out_plain = torch.zeros(m, hidden, device=dev, dtype=torch.bfloat16)
    out_accum_zero = torch.zeros(m, hidden, device=dev, dtype=torch.bfloat16)
    out_accum = addend.clone()
    stream = current_cuda_stream()

    w_p = make_ptr(
        cutlass.Float32, weights.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
    )
    id_p = make_ptr(
        cutlass.Int32, topk_ids.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
    )

    if mode in ("fp32", "fp32_strip"):
        routes = (
            torch.randn(m, topk, hidden, device=dev, dtype=torch.float32) * 0.25
        ).contiguous()
        if mode == "fp32":
            r_p = make_ptr(
                cutlass.Float32,
                routes.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            )
            for k_obj, out_t in (
                (k_plain, out_plain),
                (k_accum, out_accum_zero),
                (k_accum, out_accum),
            ):
                k_obj(
                    r_p,
                    w_p,
                    id_p,
                    make_ptr(
                        cutlass.BFloat16,
                        out_t.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    ),
                    Int32(m),
                    stream,
                )
        else:
            for strip_idx in range(hidden // 512):
                strip = routes[
                    :, :, strip_idx * 512 : (strip_idx + 1) * 512
                ].contiguous()
                r_p = make_ptr(
                    cutlass.Float32,
                    strip.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                )
                for k_obj, out_t in (
                    (k_plain, out_plain),
                    (k_accum, out_accum_zero),
                    (k_accum, out_accum),
                ):
                    k_obj.launch_strip(
                        r_p,
                        w_p,
                        id_p,
                        make_ptr(
                            cutlass.BFloat16,
                            out_t.data_ptr(),
                            cute.AddressSpace.gmem,
                            assumed_align=16,
                        ),
                        Int32(m),
                        Int32(strip_idx),
                        stream,
                    )
    else:
        routes_f16 = (
            torch.randn(m, topk, hidden, device=dev, dtype=torch.float16) * 0.25
        ).contiguous()
        scale_comp = (
            torch.ones(hidden + 3 * inter + hidden, device=dev, dtype=torch.float16)
            * 0.75
        ).contiguous()
        sc_p = make_ptr(
            cutlass.Float16,
            scale_comp.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        )
        if mode == "fp16":
            r_p = make_ptr(
                cutlass.Uint32,
                routes_f16.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            )
            for k_obj, out_t in (
                (k_plain, out_plain),
                (k_accum, out_accum_zero),
                (k_accum, out_accum),
            ):
                k_obj.launch_fp16(
                    r_p,
                    w_p,
                    id_p,
                    sc_p,
                    make_ptr(
                        cutlass.BFloat16,
                        out_t.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    ),
                    Int32(m),
                    Int32(inter),
                    stream,
                )
        else:
            for strip_idx in range(hidden // 512):
                strip = routes_f16[
                    :, :, strip_idx * 512 : (strip_idx + 1) * 512
                ].contiguous()
                r_p = make_ptr(
                    cutlass.Uint32,
                    strip.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                )
                for k_obj, out_t in (
                    (k_plain, out_plain),
                    (k_accum, out_accum_zero),
                    (k_accum, out_accum),
                ):
                    k_obj.launch_strip_fp16(
                        r_p,
                        w_p,
                        id_p,
                        sc_p,
                        make_ptr(
                            cutlass.BFloat16,
                            out_t.data_ptr(),
                            cute.AddressSpace.gmem,
                            assumed_align=16,
                        ),
                        Int32(m),
                        Int32(strip_idx),
                        Int32(inter),
                        stream,
                    )
    torch.cuda.synchronize()

    # With zero addend, accumulate_output=True must be bit-identical to accumulate_output=False.
    assert torch.equal(out_accum_zero, out_plain)
    ref = (addend.float() + out_plain.float()).to(torch.bfloat16)
    diff = (out_accum.float() - ref.float()).abs()
    assert float(diff.max().item()) <= 0.03125
    assert float((out_accum.float() - out_plain.float()).abs().mean().item()) > 0.1


@pytest.mark.parametrize("tokens", [4, 32, 320])
def test_p8_wave2_reserve_sms_and_skip_zero_scatter_all_paths(tokens: int) -> None:
    """Verify reserve_sms (0, 2, 64) bit-identity and skip_zero_scatter=True on RP2, M16 1-plane, and M64 prefill."""
    dev = _require_sm120()
    experts, hidden, intermediate, topk = 64, 5120, 256, 6
    tensors, metadata = _synthetic_per_expert_v2_dense_sidecar(
        experts=experts, hidden=hidden, intermediate=intermediate
    )
    opts = P8RuntimeOptions(
        compact_scale_storage=True,
        compact_input_storage=True,
        rp2_direct_max_tokens=16,
    )
    rt = P8NativeTPMoE(
        P8TensorSource(tensors, metadata),
        device=dev,
        tp_rank=0,
        world_size=2,
        layer=0,
        topk=topk,
        hidden=hidden,
        intermediate=intermediate,
        options=opts,
    )
    rt.install_compiled_programs(
        compile_p8_programs(rt.program_spec, tokens, 0), tokens
    )
    (spec,) = rt.scratch_specs(dev, tokens)
    scratch = torch.zeros((spec.nbytes,), dtype=torch.uint8, device=dev)

    torch.manual_seed(700 + tokens)
    x = torch.randn(tokens, hidden, device=dev, dtype=torch.bfloat16) * 0.25
    topk_ids = torch.stack(
        [torch.randperm(experts, device=dev)[:topk] for _ in range(tokens)], dim=0
    ).to(torch.int32)
    topk_w = torch.softmax(
        torch.randn(tokens, topk, device=dev, dtype=torch.float32), dim=-1
    )

    out_r0 = torch.empty(tokens, hidden, device=dev, dtype=torch.bfloat16)
    rt(x, topk_w, topk_ids, out=out_r0, scratch=scratch, reserve_sms=0)

    out_r2 = torch.empty(tokens, hidden, device=dev, dtype=torch.bfloat16)
    rt(x, topk_w, topk_ids, out=out_r2, scratch=scratch, reserve_sms=2)

    out_r64 = torch.empty(tokens, hidden, device=dev, dtype=torch.bfloat16)
    rt(x, topk_w, topk_ids, out=out_r64, scratch=scratch, reserve_sms=64)

    # Zero-initialized output with skip_zero_scatter=True must be bit-identical to default.
    out_accum_zero = torch.zeros(tokens, hidden, device=dev, dtype=torch.bfloat16)
    rt(
        x,
        topk_w,
        topk_ids,
        out=out_accum_zero,
        scratch=scratch,
        reserve_sms=2,
        skip_zero_scatter=True,
    )

    # Non-zero pre-initialized output (e.g. shared expert addend) is accumulated cleanly.
    shared_addend = (
        torch.randn(tokens, hidden, device=dev, dtype=torch.bfloat16) * 0.5
    ).contiguous()
    out_accum = shared_addend.clone()
    rt(
        x,
        topk_w,
        topk_ids,
        out=out_accum,
        scratch=scratch,
        reserve_sms=2,
        skip_zero_scatter=True,
    )
    torch.cuda.synchronize()

    assert torch.isfinite(out_r0).all()
    assert float(out_r0.float().pow(2).mean().sqrt().item()) > 0.05
    assert torch.equal(out_r2, out_r0)
    assert torch.equal(out_r64, out_r0)
    assert torch.equal(out_accum_zero, out_r0)
    ref_accum = (shared_addend.float() + out_r0.float()).to(torch.bfloat16)
    max_diff = float((out_accum.float() - ref_accum.float()).abs().max().item())
    assert max_diff <= 0.0625, f"tokens={tokens}: max_diff={max_diff}"
    assert float((out_accum.float() - out_r0.float()).abs().mean().item()) > 0.1


@pytest.mark.parametrize("tokens", [4, 32])
def test_p8_run_routed_fc1_fc2_prepacked_preserves_input_when_clear_runs(
    tokens: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_routed_fc1_fc2(prepacked_input=True, x=None) keeps skip_input_prep even when skip_all_clear=False."""
    dev = _require_sm120()
    experts, hidden, intermediate, topk = 64, 5120, 256, 6
    tensors, metadata = _synthetic_per_expert_v2_dense_sidecar(
        experts=experts, hidden=hidden, intermediate=intermediate
    )
    # debug_capture=True (for M=32) and rp2_skip_input_clear=False (for M=4) both force
    # skip_all_clear=False; mode_flags must still carry bit 2 so packed_a/scale_flat are preserved.
    opts = P8RuntimeOptions(
        compact_scale_storage=True,
        compact_input_storage=True,
        rp2_direct_max_tokens=16,
        rp2_skip_input_clear=False,
        debug_capture=True,
    )
    rt = P8NativeTPMoE(
        P8TensorSource(tensors, metadata),
        device=dev,
        tp_rank=0,
        world_size=2,
        layer=0,
        topk=topk,
        hidden=hidden,
        intermediate=intermediate,
        options=opts,
    )
    rt.install_compiled_programs(
        compile_p8_programs(rt.program_spec, tokens, 0), tokens
    )
    (spec,) = rt.scratch_specs(dev, tokens)
    scratch = torch.zeros((spec.nbytes,), dtype=torch.uint8, device=dev)

    torch.manual_seed(900 + tokens)
    x = torch.randn(tokens, hidden, device=dev, dtype=torch.bfloat16) * 0.25
    topk_ids = torch.stack(
        [torch.randperm(experts, device=dev)[:topk] for _ in range(tokens)], dim=0
    ).to(torch.int32)
    topk_w = torch.softmax(
        torch.randn(tokens, topk, device=dev, dtype=torch.float32), dim=-1
    )

    # First run full P8 to populate packed_a, scale_flat, and reference route_output.
    out_ref = torch.empty(tokens, hidden, device=dev, dtype=torch.bfloat16)
    rt(x, topk_w, topk_ids, out=out_ref, scratch=scratch)
    torch.cuda.synchronize(dev)

    views = rt.scratch_views(tokens, scratch)
    assert views["supports_prepacked_input"] is True
    packed_ref = views["packed_a"].clone()
    scale_ref = views["scale_flat"].clone()
    route_ref = views["route_output"].clone()

    # Overwrite route_output with NaN to ensure run_routed_fc1_fc2 recomputes it from prepacked_a.
    views["route_output"].fill_(float("nan"))
    route_out, _ = rt.run_routed_fc1_fc2(
        topk_w, topk_ids, scratch=scratch, x=None, prepacked_input=True
    )
    torch.cuda.synchronize(dev)

    assert torch.equal(views["packed_a"], packed_ref)
    assert torch.equal(views["scale_flat"], scale_ref)
    assert torch.equal(route_out, route_ref)

    # Unsupported arm must fail closed with RuntimeError instead of launching without skip_input_prep.
    monkeypatch.setattr(rt, "_arm_capabilities", lambda **_kw: (False, False, False))
    with pytest.raises(RuntimeError, match="prepacked_input=True"):
        rt.run_routed_fc1_fc2(
            topk_w, topk_ids, scratch=scratch, x=None, prepacked_input=True
        )
