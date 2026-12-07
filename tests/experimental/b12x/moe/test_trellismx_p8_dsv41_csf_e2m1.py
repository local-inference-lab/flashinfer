"""SM120 tests for procedural-NPK E2M1 projection, inline CSF scales, and DeepSeek-V4.1 P8 geometry."""

from __future__ import annotations

import hashlib
import pytest
import torch

import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import Int32, Int64, Uint32
from cutlass.cute.runtime import from_dlpack, make_ptr

from b12x._lib.intrinsics.atomics import ld_shared_u32
from b12x._lib.intrinsics.memory import st_global_u32
from b12x._lib.quant.csf_inline import CsfInlineReader
from b12x._lib.utils.device import current_cuda_stream
from b12x.moe._shared.kernels.npk_state_law import (
    npk_decode_states_reference,
    packed_decode_npk_to_e4m3x8,
)
from b12x.moe._shared.p8.options import P8RuntimeOptions
from b12x.moe._shared.p8.plan import P8ProgramSpec
from b12x.moe._shared.p8.rates import (
    CSF_ROW_BASE_ENCODING,
    PER_EXPERT_SCHEMA_V2,
    RATE_CODE,
    RATE_TILE_U32,
    csf_inline_geometry,
    decode_row_base_csf_plane,
    pack_row_base_csf_to_block_payload,
)


def _encode_row_base_csf(
    plane: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode a uint8 [..., cols] UE8M0 plane into row-base + 1-bit delta + uint32 exceptions."""
    flat = plane.detach().cpu().contiguous().reshape(-1, plane.shape[-1])
    rows, cols = flat.shape
    hist = torch.zeros((rows, 256), dtype=torch.int32)
    hist.scatter_add_(1, flat.to(torch.int64), torch.ones_like(flat, dtype=torch.int32))
    base = (hist[:, :-1] + hist[:, 1:]).argmax(dim=1).to(torch.uint8)
    delta = flat.to(torch.int16) - base[:, None].to(torch.int16)
    in_range = (delta == 0) | (delta == 1)
    bits = (delta == 1).to(torch.uint8)
    pad = (8 - (cols % 8)) % 8
    if pad:
        bits = torch.cat((bits, torch.zeros((rows, pad), dtype=torch.uint8)), dim=1)
    shifts = torch.arange(8, dtype=torch.uint8)
    bitplane = (
        (bits.reshape(rows, -1, 8) << shifts)
        .sum(dim=-1, dtype=torch.int16)
        .to(torch.uint8)
        .contiguous()
    )
    exc_flat = (~in_range).reshape(-1).nonzero(as_tuple=False).squeeze(-1)
    exceptions = flat.reshape(-1)[exc_flat].to(torch.uint8).contiguous()
    exc_index = exc_flat.to(torch.uint32).contiguous()
    return base.contiguous(), bitplane, exceptions, exc_index


class _NpkDecodeAllStates:
    def __init__(self, alphabet: str):
        self.alphabet = alphabet

    @cute.kernel
    def kernel(self, out_lo: cute.Tensor):
        tidx = cute.arch.thread_idx()[0] + cute.arch.block_idx()[0] * Int32(256)
        lo, _ = packed_decode_npk_to_e4m3x8(
            Uint32(tidx), Uint32(tidx), 4, self.alphabet
        )
        out_lo[tidx] = lo

    @cute.jit
    def __call__(self, out_lo: cute.Tensor, stream):
        self.kernel(out_lo).launch(grid=(256, 1, 1), block=(256, 1, 1), stream=stream)


class _CsfExpandAllGroups:
    def __init__(self, geom: tuple[int, ...]):
        self.reader = CsfInlineReader(geom)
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


def _require_sm120():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12:
        pytest.skip("SM120 GPU required")


@pytest.mark.parametrize("alphabet", ["e4m3", "e2m1"])
def test_npk_inline_ptx_matches_reference_all_65536_states(alphabet: str) -> None:
    _require_sm120()
    dev = torch.device("cuda")
    out_lo = torch.empty(65536, dtype=torch.int32, device=dev)
    runner = _NpkDecodeAllStates(alphabet)
    runner(from_dlpack(out_lo), current_cuda_stream())
    torch.cuda.synchronize()
    got_u8 = ((out_lo.cpu() >> 24) & 0xFF).to(torch.uint8)
    ref_u8 = npk_decode_states_reference(
        torch.arange(65536, dtype=torch.int32), alphabet=alphabet
    )
    got_canon = torch.where(got_u8 == 0x80, torch.zeros_like(got_u8), got_u8)
    ref_canon = torch.where(ref_u8 == 0x80, torch.zeros_like(ref_u8), ref_u8)
    assert torch.equal(got_canon, ref_canon), (
        f"{alphabet} mismatch count: {int((got_canon != ref_canon).sum().item())}/65536"
    )


@pytest.mark.parametrize(
    ("experts", "rows", "cols", "group_rows"),
    [
        (8, 2304, 160, 1152),  # W13 geometry (C divisible by 8, 2 sections)
        (8, 5120, 36, None),  # W2 geometry (C divisible by 4 but not 8, 1 section)
    ],
)
def test_row_base_csf_inline_block_payload_roundtrip(
    experts: int, rows: int, cols: int, group_rows: int | None
) -> None:
    _require_sm120()
    dev = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(17)
    base_val = torch.randint(
        115, 130, (experts, rows, 1), generator=gen, dtype=torch.int32
    )
    delta = torch.randint(0, 2, (experts, rows, cols), generator=gen, dtype=torch.int32)
    plane = (base_val + delta).to(torch.uint8)
    # Inject ~6% multi-step exceptions across rows and columns.
    exc_mask = torch.rand((experts, rows, cols), generator=gen) < 0.06
    exc_vals = torch.randint(
        105, 142, (experts, rows, cols), generator=gen, dtype=torch.int32
    ).to(torch.uint8)
    plane = torch.where(exc_mask, exc_vals, plane)

    rb, bp, ex, ei = _encode_row_base_csf(plane)
    assert torch.equal(
        decode_row_base_csf_plane(rb, bp, ex, ei, shape=(experts, rows, cols)), plane
    )

    payload = pack_row_base_csf_to_block_payload(
        rb,
        bp,
        ex,
        ei,
        experts=experts,
        rows=rows,
        columns=cols,
        group_rows=group_rows,
        device=dev,
    )
    sections = 1 if group_rows is None else rows // group_rows
    sec_rows = rows if group_rows is None else group_rows
    geom = csf_inline_geometry(
        experts=experts, section_rows=sec_rows, columns=cols, sections=sections
    )
    out = torch.empty((experts, rows, cols), dtype=torch.uint8, device=dev)
    runner = _CsfExpandAllGroups(geom)
    runner(
        make_ptr(
            cutlass.Uint8,
            payload.storage.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
        make_ptr(
            cutlass.Uint8, out.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
        ),
        Int32(sections * (sec_rows // 128) * (cols // 4)),
        Int32(experts),
        current_cuda_stream(),
    )
    torch.cuda.synchronize()
    assert torch.equal(out.cpu(), plane)


def test_p8_program_spec_supports_dsv41_geometry_and_csf_inline() -> None:
    opts = P8RuntimeOptions(
        compact_scale_storage=True,
        compact_input_storage=True,
        csf_inline_scales=True,
    )
    spec_a = P8ProgramSpec.from_options(
        opts,
        rate_set=("k2", "k3", "k4"),
        alphabet="e4m3",
        experts=384,
        hidden=5120,
        intermediate=1152,
        topk=6,
    )
    spec_b = P8ProgramSpec.from_options(
        opts,
        rate_set=("k2", "k3", "k4"),
        alphabet="e2m1",
        experts=384,
        hidden=5120,
        intermediate=1152,
        topk=6,
    )
    assert spec_a.csf_inline_scales is True
    assert spec_a.alphabet == "e4m3"
    assert spec_b.alphabet == "e2m1"
    assert spec_a != spec_b
    assert (spec_b.experts, spec_b.hidden, spec_b.intermediate, spec_b.topk) == (
        384,
        5120,
        1152,
        6,
    )


def test_p8_csf_inline_rejects_direct_tile_m_32() -> None:
    from b12x.moe._shared.p8.plan import P8LaunchConfig, launch_spec
    from b12x.moe.fused_moe.trellismx_p8 import (
        P8_BACKEND,
        P8_TUNING,
        TrellisMxP8Query,
        _p8_parameter_space,
        _validate_p8_config,
    )

    assert P8_TUNING.query_schema_version == 37
    query_csf = TrellisMxP8Query(
        backend=P8_BACKEND,
        package="b12x.moe._shared.p8",
        options="dsv41",
        num_experts=384,
        hidden_size=5120,
        intermediate_size=1152,
        top_k=6,
        num_tokens=16,
        bits=3,
        rate_set=("k2", "k3", "k4"),
        direct_tokens=16,
        csf_inline_scales=True,
    )
    space_csf = _p8_parameter_space(query_csf, device=None)
    assert all(cfg["direct_tile_m"] == 0 for cfg in space_csf.configurations())

    bad_cfg = P8LaunchConfig(
        backend=P8_BACKEND,
        direct_tile_m=32,
        grouped_tile_m=0,
        fc1_pipeline_stages=2,
        fc1_warps=4,
        rp2_stride=192,
        mac=0,
    )
    with pytest.raises(ValueError, match="direct_tile_m=32 is unsupported"):
        _validate_p8_config(query_csf, bad_cfg, device=None)

    opts_csf = P8RuntimeOptions(
        compact_scale_storage=True,
        compact_input_storage=True,
        csf_inline_scales=True,
    )
    spec_csf = P8ProgramSpec.from_options(
        opts_csf,
        rate_set=("k2", "k3", "k4"),
        alphabet="e2m1",
        experts=384,
        hidden=5120,
        intermediate=1152,
        topk=6,
    )
    with pytest.raises(ValueError, match="direct_tile_m=32 is unsupported"):
        launch_spec(spec_csf, bad_cfg)

    query_dense = TrellisMxP8Query(
        backend=P8_BACKEND,
        package="b12x.moe._shared.p8",
        options="dsv41",
        num_experts=384,
        hidden_size=5120,
        intermediate_size=1152,
        top_k=6,
        num_tokens=16,
        bits=3,
        rate_set=("k2", "k3", "k4"),
        direct_tokens=16,
        csf_inline_scales=False,
    )
    space_dense = _p8_parameter_space(query_dense, device=None)
    assert {cfg["direct_tile_m"] for cfg in space_dense.configurations()} == {0, 32}
    _validate_p8_config(query_dense, bad_cfg, device=None)


def test_p8_e384_and_m256_csf_smem_budgets_fit_default_48kib() -> None:
    from b12x.moe._shared.p8.kernels.grouped_fc2_grid376 import (
        P8CoupledPrefillFC2Kernel,
    )
    from b12x.moe._shared.p8.kernels.route_hoist_prefill import (
        P8CoupledPrefillFC1Kernel,
        P8MixedPartitionKernel,
    )

    assert P8MixedPartitionKernel.shared_words >= 2592

    fc1 = P8CoupledPrefillFC1Kernel(trellis_bits=4)
    assert fc1.coop_super_offset >= 388 * 4
    assert fc1.coop_shared_bytes <= 49152

    fc2 = P8CoupledPrefillFC2Kernel(trellis_bits=4)
    assert fc2.coop_super_offset >= 388 * 4
    assert fc2.coop_shared_bytes <= 49152
    assert fc2.coop_n64_asfa_bytes == fc2.coop_n64_sfb_offset + 512
    assert fc2.coop_n64_dec_b_start + 2 * fc2.coop_n64_dec_b_slot_bytes <= 49152


@pytest.mark.parametrize("route_dtype", [torch.float32, torch.float16])
def test_p8_coupled_topk6_reducer_matches_reference(route_dtype: torch.dtype) -> None:
    _require_sm120()
    from b12x.moe._shared.p8.kernels.p8_coupled_topk import P8CoupledTopKSumKernel

    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(41)
    m, hidden, experts, inter = 37, 5120, 384, 1152
    routes6 = (
        torch.randn((m, 6, hidden), generator=gen, device=dev, dtype=torch.float32)
        * 0.25
    )
    if route_dtype == torch.float16:
        routes6 = routes6.to(torch.float16)
    weights6 = torch.rand((m, 6), generator=gen, device=dev, dtype=torch.float32)
    weights6[0, 2] = 0.0
    weights6[5, 0] = 0.0

    # Pad to topk=8 with two zero-weight routes so the specialized topk==6 path
    # is verified bit-for-bit against the reference topk==8 path (including the
    # fused Hadamard + svh epilogue on the FP16 route path).
    routes8 = torch.cat(
        (routes6, torch.zeros((m, 2, hidden), device=dev, dtype=route_dtype)), dim=1
    ).contiguous()
    weights8 = torch.cat(
        (weights6, torch.zeros((m, 2), device=dev, dtype=torch.float32)), dim=1
    ).contiguous()
    scale_component = torch.ones(
        hidden + experts * 3 * inter + hidden, device=dev, dtype=torch.float16
    )

    out6 = torch.empty((m, hidden), device=dev, dtype=torch.bfloat16)
    out8 = torch.empty((m, hidden), device=dev, dtype=torch.bfloat16)
    k6 = P8CoupledTopKSumKernel(topk=6, hidden=hidden, experts=experts)
    k8 = P8CoupledTopKSumKernel(topk=8, hidden=hidden, experts=experts)
    stream = current_cuda_stream()
    if route_dtype == torch.float32:
        k6(
            make_ptr(
                cutlass.Float32,
                routes6.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            make_ptr(
                cutlass.Float32,
                weights6.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            make_ptr(
                cutlass.BFloat16,
                out6.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            Int32(m),
            stream,
        )
        k8(
            make_ptr(
                cutlass.Float32,
                routes8.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            make_ptr(
                cutlass.Float32,
                weights8.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            make_ptr(
                cutlass.BFloat16,
                out8.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            Int32(m),
            stream,
        )
    else:
        k6.launch_fp16(
            make_ptr(
                cutlass.Uint16,
                routes6.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            make_ptr(
                cutlass.Float32,
                weights6.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            make_ptr(
                cutlass.Float16,
                scale_component.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            make_ptr(
                cutlass.BFloat16,
                out6.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            Int32(m),
            Int32(inter),
            stream,
        )
        k8.launch_fp16(
            make_ptr(
                cutlass.Uint16,
                routes8.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            make_ptr(
                cutlass.Float32,
                weights8.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            make_ptr(
                cutlass.Float16,
                scale_component.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            make_ptr(
                cutlass.BFloat16,
                out8.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            Int32(m),
            Int32(inter),
            stream,
        )
    torch.cuda.synchronize()
    assert torch.equal(out6, out8)


def test_p8_native_compile_version_and_contract_pin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pin glm53.p8.native.tp compile version (42), option pruning, and carveout/signatures."""
    import dataclasses
    import inspect
    import json

    from b12x.moe._shared.kernels import w4a8_npk_decode
    from b12x.moe._shared.p8 import options as p8_options
    from b12x.moe._shared.p8 import p8_native_kernel
    from b12x.moe._shared.p8.kernels import npk_decode, p8_small_m
    from b12x.moe.fused_moe import _tuning

    # Candidate contract version stays aligned with #69 (81).
    assert _tuning.TUNING.candidate_contract_version == 81

    # Pruned P8 options are completely absent from P8RuntimeOptions and P8ProgramSpec.
    pruned = {
        "fc1_warp_quant",
        "tile_major_tasks",
        "fc1_a_swizzle_rotate",
        "fc1_exact_staging",
    }
    opt_fields = {f.name for f in dataclasses.fields(p8_options.P8RuntimeOptions)}
    spec_fields = {f.name for f in dataclasses.fields(P8ProgramSpec)}
    assert pruned.isdisjoint(opt_fields)
    assert pruned.isdisjoint(spec_fields)
    assert "csf_inline_scales" in opt_fields
    assert "csf_inline_scales" in spec_fields
    assert p8_options.GLM53_PER_EXPERT_SERVING_OPTIONS == dataclasses.replace(
        p8_options.GLM53_SERVING_OPTIONS,
        compact_scale_storage=True,
        compact_input_storage=True,
    )

    # p8_small_m launch uses preferred_smem_carveout=100 alongside min_blocks_per_mp=2.
    small_m_src = inspect.getsource(p8_small_m.P8SmallMPhase2Kernel.__call__)
    assert "min_blocks_per_mp=2" in small_m_src
    assert "preferred_smem_carveout=100" in small_m_src

    # Unused allow_k4 parameter is removed from w4a8_trellis_task_pair_words.
    assert (
        "allow_k4"
        not in inspect.signature(npk_decode.w4a8_trellis_task_pair_words).parameters
    )

    # Non-P8 W4A8 NPK decode declares alphabet parameter and rejects non-e4m3.
    assert (
        "alphabet"
        in inspect.signature(
            w4a8_npk_decode._w4a8_trellis_pair_words_codebook
        ).parameters
    )
    assert (
        "alphabet"
        in inspect.signature(w4a8_npk_decode._w4a8_npk_decode_both).parameters
    )

    # Pin glm53.p8.native.tp compile version (42) via CPU-only _build_arm trace capture.
    captured_specs = []

    def _fake_compile(*_args, **kwargs):
        captured_specs.append(kwargs["compile_spec"])
        return object()

    monkeypatch.setattr(p8_native_kernel, "b12x_compile", _fake_compile)
    monkeypatch.setattr(p8_native_kernel, "current_cuda_stream", lambda: None)
    monkeypatch.setattr(p8_native_kernel, "attach_programs", lambda obj, *_a: obj)

    opts = P8RuntimeOptions(
        compact_scale_storage=True,
        compact_input_storage=True,
        csf_inline_scales=True,
    )
    spec = P8ProgramSpec.from_options(
        opts,
        rate_set=("k2", "k3", "k4"),
        alphabet="e2m1",
        experts=384,
        hidden=5120,
        intermediate=1152,
        topk=6,
    )
    p8_native_kernel._build_arm(spec, (True, True, 16, 192, False, False))
    assert len(captured_specs) == 1
    compile_spec = captured_specs[0]
    assert compile_spec.kernel_id == "glm53.p8.native.tp"
    assert p8_native_kernel.P8_NATIVE_COMPILE_VERSION == 43
    assert compile_spec.version == 43
    payload = json.loads(compile_spec.json_key)
    field_map = (
        dict(payload["facts"])
        if isinstance(payload["facts"], list)
        else payload["facts"]
    )
    assert field_map["csf_inline_scales"] == 1
    assert field_map["alphabet"] == "e2m1"
    assert field_map["experts"] == 384
    assert "swiglu_limit" in field_map
    assert "strip_reduce" not in field_map
    assert pruned.isdisjoint(field_map)


@pytest.mark.parametrize(
    ("alphabet", "compander"), [("e2m1", "1.4"), ("hybrid", "2.0")]
)
def test_non_p8_trellismx_fallback_rejects_non_e4m3_alphabet(
    alphabet: str, compander: str
) -> None:
    """Unattached non-e4m3 TrellisMX bundles must fail closed on non-P8 fallback."""
    from b12x.moe import fused_moe as moe
    from b12x.moe.fused_moe.trellismx import prepare_trellismx_experts

    gen = torch.Generator().manual_seed(7)
    experts, hidden, inter, bits, top_k = 32, 512, 256, 4, 4
    tensors = {
        "w13_trellis": torch.randint(
            0,
            1 << 15,
            (2, experts, hidden // 16, inter // 16, 16 * bits),
            generator=gen,
            dtype=torch.int16,
        ),
        "w2_trellis": torch.randint(
            0,
            1 << 15,
            (experts, inter // 16, hidden // 16, 16 * bits),
            generator=gen,
            dtype=torch.int16,
        ),
        "w13_scale_ue8m0": torch.full(
            (experts, 2 * inter, hidden // 32), 127, dtype=torch.uint8
        ),
        "w2_scale_ue8m0": torch.full(
            (experts, hidden, inter // 32), 127, dtype=torch.uint8
        ),
        "intermediate_scales_fp16": torch.ones(
            (experts, 3 * inter), dtype=torch.float16
        ),
        "coupled_sign_draw_u8": torch.zeros(experts, dtype=torch.uint8),
        "gate_up_suh_fp16": torch.ones(hidden, dtype=torch.float16),
        "down_svh_fp16": torch.ones(hidden, dtype=torch.float16),
    }
    metadata = {
        "law": "procedural-npk",
        "compander_scale": compander,
        "alphabet": alphabet,
        "scale": "ue8m0-k32",
        "boundary": "coupled-h512-h128-suh-svh-v1",
        "activation": "silu-cap10",
        "bits": str(bits),
        "hidden": str(hidden),
        "experts_start": "0",
        "experts_end": str(experts),
        "intermediate_per_rank": str(inter),
        "topk": str(top_k),
        "world_size": "1",
        "slice_begin": "0",
        "slice_end": str(inter),
        "schema": "test-trellismx-sidecar.v1",
    }
    prepared = prepare_trellismx_experts(
        tensors,
        metadata,
        num_experts=experts,
        hidden_size=hidden,
        intermediate_size=inter,
        top_k=top_k,
        device=torch.device("cpu"),
    )
    assert prepared._impl.representation.value.trellis_alphabet == alphabet
    with pytest.raises(ValueError, match="alphabet='e4m3' only"):
        moe.plan_execution(
            experts=prepared,
            capacity=moe.ExecutionCapacity(max_tokens=8, top_k=top_k),
        )
