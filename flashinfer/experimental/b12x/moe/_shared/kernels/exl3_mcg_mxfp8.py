"""MXFP8-activation prefill path for EXL3 MCG routed MoE weights.

Reuses canonical W4A16 EXL3 MCG weight tensors (``w13``, ``w2``, ``gate_suh``,
``intermediate_rotations``, ``down_svh``) with zero repacking or extra weight
storage:
  1. ``Exl3McgInputRotationKernel`` rotates ``x [M, H] (bf16)`` via
     ``H128(fp16(x) * gate_suh) -> x_rot [M, H] (bf16)`` in one zero-SMEM pass.
  2. ``MoEDynamicKernelBackend(quant_recipe="w4a8_trellis", trellis_codebook="mcg",
     split_materialized=True, trellis_output_svh=True)`` quantizes ``x_rot``
     once per token to MXFP8 with the native t256 K32 permutation, runs
     ``W4A8MaterializedPhase1Kernel`` (``fc1_bits``) and
     ``W4A8MaterializedPhase2Kernel`` (``fc2_bits``) on SM120/SM121
     ``mxfp8_mma_m16n8k32_f32_e4m3``, and applies the fused output
     ``H128(y) * down_svh[expert]`` + coalesced BF16x2 scatter-add in Phase 2.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
import os

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import make_ptr
from cutlass.cutlass_dsl import Int32
import torch

from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile
from b12x._lib.scratch_layout import align_up, dtype_nbytes
from b12x._lib.utils.device import current_cuda_stream, effective_cooperative_sms
from b12x.moe._shared.kernels.dynamic.kernel import MoEDynamicKernelBackend
from b12x.moe._shared.kernels.w4a8_trellis_decode import _w4a8_had128_quad

EXL3_MCG_MXFP8_TILE_M = 64
EXL3_MCG_MXFP8_TILE_N = 128
EXL3_MCG_MXFP8_MIN_TOKENS = 256
_ALIGN = 256


def exl3_mcg_mxfp8_enabled() -> bool:
    return os.environ.get("B12X_EXL3_MCG_MXFP8_PREFILL", "1") != "0"


def exl3_mcg_mxfp8_cap_w4a16_enabled() -> bool:
    return os.environ.get("B12X_EXL3_MCG_MXFP8_CAP_W4A16", "0") == "1"


def exl3_mcg_mxfp8_eligible(
    *,
    quant_mode: str,
    full_rotation: bool,
    trellis_codebook: str | None,
    intermediate_hadamard: bool,
    projection_mixed_trellis: bool,
    trellis_pair_kinds,
    trellis_bits: int | None,
    fc2_trellis_bits: int | None,
    activation: str,
    hidden_size: int,
    intermediate_size: int,
    capacity_tokens: int,
    raw_routes: bool,
    apply_router_weight_on_input: bool,
    collect_activation_amax: bool,
    deterministic_output: bool,
    dtype: torch.dtype,
    enabled: bool,
) -> bool:
    if not enabled:
        return False
    fc2 = trellis_bits if fc2_trellis_bits is None else fc2_trellis_bits
    return bool(
        quant_mode == "w4a16"
        and full_rotation
        and str(trellis_codebook or "").lower() == "mcg"
        and not intermediate_hadamard
        and not projection_mixed_trellis
        and trellis_pair_kinds is None
        and trellis_bits in (2, 3, 4)
        and fc2 in (2, 3, 4)
        and activation in ("silu", "situ")
        and hidden_size > 0
        and hidden_size % 256 == 0
        and intermediate_size > 0
        and intermediate_size % 128 == 0
        and int(capacity_tokens) >= EXL3_MCG_MXFP8_MIN_TOKENS
        and not raw_routes
        and not apply_router_weight_on_input
        and not collect_activation_amax
        and not deterministic_output
        and dtype == torch.bfloat16
    )


class Exl3McgInputRotationKernel:
    """Zero-SMEM input boundary: ``x [M, H] (bf16) -> H128(fp16(x) * suh) -> out [M, H] (bf16)``."""

    def __init__(self, *, hidden_size: int):
        if hidden_size <= 0 or hidden_size % 128 != 0:
            raise ValueError(
                f"hidden_size must be a positive multiple of 128, got {hidden_size}"
            )
        self.hidden_size = int(hidden_size)
        self.blocks_per_row = self.hidden_size // 128

    @cute.jit
    def __call__(
        self,
        x_in: cute.Tensor,    # [M, H] bf16
        suh: cute.Tensor,     # [H] fp16
        x_out: cute.Tensor,   # [M, H] bf16
        num_tokens: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        total_warps = num_tokens * Int32(self.blocks_per_row)
        grid_x = (total_warps + Int32(3)) >> Int32(2)
        self.kernel(x_in, suh, x_out, total_warps).launch(
            grid=(grid_x, 1, 1),
            block=(128, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        x_in: cute.Tensor,
        suh: cute.Tensor,
        x_out: cute.Tensor,
        total_warps: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        tid = Int32(tidx)
        warp_global = Int32(bidx) * Int32(4) + (tid >> Int32(5))
        lane = tid & Int32(31)
        if warp_global < total_warps:
            token = warp_global // Int32(self.blocks_per_row)
            block = warp_global - token * Int32(self.blocks_per_row)
            col = block * Int32(128) + lane * Int32(4)

            v0 = cutlass.Float16(x_in[token, col + Int32(0)].to(cutlass.Float32)).to(
                cutlass.Float32
            ) * cutlass.Float32(suh[col + Int32(0)])
            v1 = cutlass.Float16(x_in[token, col + Int32(1)].to(cutlass.Float32)).to(
                cutlass.Float32
            ) * cutlass.Float32(suh[col + Int32(1)])
            v2 = cutlass.Float16(x_in[token, col + Int32(2)].to(cutlass.Float32)).to(
                cutlass.Float32
            ) * cutlass.Float32(suh[col + Int32(2)])
            v3 = cutlass.Float16(x_in[token, col + Int32(3)].to(cutlass.Float32)).to(
                cutlass.Float32
            ) * cutlass.Float32(suh[col + Int32(3)])

            h0, h1, h2, h3 = _w4a8_had128_quad(v0, v1, v2, v3, lane)

            x_out[token, col + Int32(0)] = cutlass.BFloat16(h0)
            x_out[token, col + Int32(1)] = cutlass.BFloat16(h1)
            x_out[token, col + Int32(2)] = cutlass.BFloat16(h2)
            x_out[token, col + Int32(3)] = cutlass.BFloat16(h3)


class _InputRotLaunch:
    def __init__(self, kernel: Exl3McgInputRotationKernel):
        self._kernel = kernel

    @cute.jit
    def __call__(
        self,
        x_ptr: cute.Pointer,
        suh_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        num_tokens: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        h = self._kernel.hidden_size
        x_t = cute.make_tensor(
            x_ptr, layout=cute.make_layout((num_tokens, h), stride=(h, 1))
        )
        suh_t = cute.make_tensor(
            suh_ptr, layout=cute.make_layout((h,), stride=(1,))
        )
        out_t = cute.make_tensor(
            out_ptr, layout=cute.make_layout((num_tokens, h), stride=(h, 1))
        )
        self._kernel(x_t, suh_t, out_t, num_tokens, stream)


@dataclass(frozen=True)
class Exl3McgMxfp8Launches:
    input_rot: object
    dynamic_moe: object
    num_experts: int
    hidden_size: int
    intermediate_size: int
    top_k: int
    fc1_bits: int
    fc2_bits: int
    activation: str
    broadcast_svh: bool
    ids_dtype: torch.dtype
    tile_m: int = EXL3_MCG_MXFP8_TILE_M
    reserve_sms: int = 0
    fast_math: bool = False


@dataclass
class Exl3McgMxfp8Buffers:
    x_rot: torch.Tensor
    packed_a: torch.Tensor
    scale_flat: torch.Tensor
    intermediate_u32: torch.Tensor
    ctrl_zero_region: torch.Tensor
    barrier_count: torch.Tensor
    barrier_epoch: torch.Tensor
    pair_head: torch.Tensor
    producers_done: torch.Tensor
    all_pub: torch.Tensor
    task_head: torch.Tensor
    task_tail: torch.Tensor
    task_ready: torch.Tensor
    task_expert: torch.Tensor
    task_m_tile: torch.Tensor
    task_slice_begin: torch.Tensor
    task_slice_count: torch.Tensor
    task_valid_rows: torch.Tensor
    tile_write_count: torch.Tensor
    row_counts: torch.Tensor
    expert_write_rows: torch.Tensor
    expert_tile_base: torch.Tensor
    token_map: torch.Tensor
    token_weights: torch.Tensor
    ones: torch.Tensor
    sentinel_u32: torch.Tensor
    dummy_w13: torch.Tensor
    dummy_w2: torch.Tensor
    rows_padded: int
    max_tasks: int
    phys_tiles: int


def exl3_mcg_mxfp8_geometry(
    *,
    max_tokens: int,
    num_experts: int,
    top_k: int,
    intermediate_size: int,
    tile_m: int = EXL3_MCG_MXFP8_TILE_M,
) -> tuple[int, int, int]:
    phys_tiles = int(num_experts) + (int(max_tokens) * int(top_k) + tile_m - 1) // tile_m
    rows_padded = phys_tiles * tile_m
    gate_tile_cnt = max(int(intermediate_size) // EXL3_MCG_MXFP8_TILE_N, 1)
    max_tasks = phys_tiles * gate_tile_cnt
    return phys_tiles, rows_padded, max_tasks


def _ctrl_layout(
    *,
    num_experts: int,
    rows_padded: int,
    max_tasks: int,
    phys_tiles: int,
) -> tuple[int, int, dict[str, tuple[int, int, torch.dtype]]]:
    off = 0
    fields: dict[str, tuple[int, int, torch.dtype]] = {}

    def _add(name: str, count: int, dtype: torch.dtype) -> None:
        nonlocal off
        off = align_up(off, 16)
        nbytes = int(count) * dtype_nbytes(dtype)
        fields[name] = (off, int(count), dtype)
        off += nbytes

    for name in (
        "barrier_count",
        "barrier_epoch",
        "pair_head",
        "producers_done",
        "all_pub",
        "task_head",
        "task_tail",
        "sentinel_u32",
    ):
        _add(name, 1, torch.uint32 if name == "sentinel_u32" else torch.int32)
    for name in (
        "task_ready",
        "task_expert",
        "task_m_tile",
        "task_slice_begin",
        "task_slice_count",
        "task_valid_rows",
    ):
        _add(name, max_tasks, torch.int32)
    _add("tile_write_count", phys_tiles, torch.int32)
    _add("row_counts", num_experts, torch.int32)
    _add("expert_write_rows", num_experts, torch.int32)
    _add("expert_tile_base", num_experts + 1, torch.int32)
    # Write-before-read routing arrays sit after the zeroed barrier/queue prefix
    # so per-launch resets avoid clearing 256+ KiB of overwritten token arrays.
    zero_bytes = align_up(off, 16)
    _add("token_map", rows_padded, torch.int32)
    _add("token_weights", rows_padded, torch.float32)
    return align_up(off, _ALIGN), zero_bytes, fields


def exl3_mcg_mxfp8_scratch_nbytes(
    *,
    max_tokens: int,
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    tile_m: int = EXL3_MCG_MXFP8_TILE_M,
) -> int:
    phys_tiles, rows_padded, max_tasks = exl3_mcg_mxfp8_geometry(
        max_tokens=max_tokens,
        num_experts=num_experts,
        top_k=top_k,
        intermediate_size=intermediate_size,
        tile_m=tile_m,
    )
    ctrl_bytes, _zero_bytes, _ = _ctrl_layout(
        num_experts=num_experts,
        rows_padded=rows_padded,
        max_tasks=max_tasks,
        phys_tiles=phys_tiles,
    )
    total = 0
    total += align_up(int(max_tokens) * int(hidden_size) * 2, _ALIGN)
    total += align_up(int(max_tokens) * int(hidden_size), _ALIGN)
    total += align_up(int(max_tokens) * (int(hidden_size) // 8), _ALIGN)
    total += align_up(
        rows_padded * (int(intermediate_size) + int(intermediate_size) // 32), _ALIGN
    )
    total += ctrl_bytes
    total += _ALIGN  # dummy_w13 / dummy_w2
    return total


def carve_exl3_mcg_mxfp8_buffers(
    scratch_u8: torch.Tensor,
    *,
    ones: torch.Tensor,
    max_tokens: int,
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    tile_m: int = EXL3_MCG_MXFP8_TILE_M,
) -> Exl3McgMxfp8Buffers:
    phys_tiles, rows_padded, max_tasks = exl3_mcg_mxfp8_geometry(
        max_tokens=max_tokens,
        num_experts=num_experts,
        top_k=top_k,
        intermediate_size=intermediate_size,
        tile_m=tile_m,
    )
    ctrl_bytes, ctrl_zero_bytes, ctrl_fields = _ctrl_layout(
        num_experts=num_experts,
        rows_padded=rows_padded,
        max_tasks=max_tasks,
        phys_tiles=phys_tiles,
    )
    inter_bytes = rows_padded * (int(intermediate_size) + int(intermediate_size) // 32)
    need = exl3_mcg_mxfp8_scratch_nbytes(
        max_tokens=max_tokens,
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        top_k=top_k,
        tile_m=tile_m,
    )
    flat = scratch_u8.view(torch.uint8).reshape(-1)
    if flat.numel() < need:
        raise RuntimeError(
            f"EXL3 MCG MXFP8 scratch arena too small: have {flat.numel()} bytes, need {need}"
        )

    off = 0

    def _take(nbytes: int) -> torch.Tensor:
        nonlocal off
        start = align_up(off, _ALIGN)
        end = start + nbytes
        off = end
        return flat[start:end]

    x_rot = _take(int(max_tokens) * int(hidden_size) * 2).view(torch.bfloat16).view(
        int(max_tokens), int(hidden_size)
    )
    packed_a = _take(int(max_tokens) * int(hidden_size))
    scale_flat = _take(int(max_tokens) * (int(hidden_size) // 8))
    intermediate_u32 = _take(inter_bytes).view(torch.int32)
    ctrl_region = _take(ctrl_bytes)
    ctrl_zero_region = ctrl_region[:ctrl_zero_bytes]
    dummy = _take(64)

    views: dict[str, torch.Tensor] = {}
    for name, (foff, count, dtype) in ctrl_fields.items():
        es = dtype_nbytes(dtype)
        views[name] = ctrl_region[foff : foff + count * es].view(dtype)

    return Exl3McgMxfp8Buffers(
        x_rot=x_rot,
        packed_a=packed_a,
        scale_flat=scale_flat,
        intermediate_u32=intermediate_u32,
        ctrl_zero_region=ctrl_zero_region,
        barrier_count=views["barrier_count"],
        barrier_epoch=views["barrier_epoch"],
        pair_head=views["pair_head"],
        producers_done=views["producers_done"],
        all_pub=views["all_pub"],
        task_head=views["task_head"],
        task_tail=views["task_tail"],
        task_ready=views["task_ready"],
        task_expert=views["task_expert"],
        task_m_tile=views["task_m_tile"],
        task_slice_begin=views["task_slice_begin"],
        task_slice_count=views["task_slice_count"],
        task_valid_rows=views["task_valid_rows"],
        tile_write_count=views["tile_write_count"],
        row_counts=views["row_counts"],
        expert_write_rows=views["expert_write_rows"],
        expert_tile_base=views["expert_tile_base"],
        token_map=views["token_map"],
        token_weights=views["token_weights"],
        ones=ones,
        sentinel_u32=views["sentinel_u32"],
        dummy_w13=dummy[:16],
        dummy_w2=dummy[16:32],
        rows_padded=rows_padded,
        max_tasks=max_tasks,
        phys_tiles=phys_tiles,
    )


def compile_exl3_mcg_mxfp8_prefill(
    *,
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    fc1_bits: int,
    fc2_bits: int,
    activation: str,
    broadcast_svh: bool,
    ids_dtype: torch.dtype,
    device: torch.device,
    tile_m: int = EXL3_MCG_MXFP8_TILE_M,
    reserve_sms: int = 0,
    fast_math: bool = False,
) -> Exl3McgMxfp8Launches:
    from cutlass.base_dsl.compiler import OptLevel
    from b12x.moe.fused_moe._impl import _DynamicMoEW4A8Launch

    E, K, n = int(num_experts), int(hidden_size), int(intermediate_size)
    if K <= 0 or K % 256 != 0:
        raise ValueError(
            f"EXL3 MCG MXFP8 prefill requires hidden_size divisible by 256, got {K}"
        )
    if n <= 0 or n % 128 != 0:
        raise ValueError(
            f"EXL3 MCG MXFP8 prefill requires intermediate_size divisible by 128, got {n}"
        )
    target_device = torch.device(device)
    dev_ctx = (
        torch.cuda.device(target_device)
        if target_device.type == "cuda"
        else contextlib.nullcontext()
    )
    with dev_ctx:
        compile_stream = (
            cuda.CUstream(int(torch.cuda.current_stream(target_device).cuda_stream))
            if target_device.type == "cuda"
            else current_cuda_stream()
        )
        w1_n = 2 * n
        ids_cutlass = cutlass.Int32 if ids_dtype == torch.int32 else cutlass.Int64
        ids_align = 4 if ids_dtype == torch.int32 else 8

        rot_kernel = Exl3McgInputRotationKernel(hidden_size=K)
        rot_launcher = _InputRotLaunch(rot_kernel)
        compiled_rot = b12x_compile(
            rot_launcher,
            make_ptr(cutlass.BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Float16, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
            Int32(1),
            compile_stream,
            compile_spec=KernelCompileSpec.from_fields(
                "b12x.exl3_mcg_mxfp8.input_rot", 1, ("hidden", K)
            ),
            dsl_compile_options=OptLevel(2),
        )

        dyn_kernel = MoEDynamicKernelBackend(
            16,
            (tile_m, EXL3_MCG_MXFP8_TILE_N),
            activation=activation,
            fast_math=bool(fast_math),
            quant_recipe="w4a8_trellis",
            w4a8_repacked=True,
            num_topk=int(top_k),
            trellis_bits=int(fc1_bits),
            fc2_trellis_bits=int(fc2_bits),
            trellis_codebook="mcg",
            trellis_intermediate_hadamard=False,
            trellis_direct_lut=False,
            trellis_output_svh=True,
            trellis_broadcast_svh=bool(broadcast_svh),
            direct_routing=False,
            materialize_intermediate=True,
            share_input_across_experts=True,
        )
        dyn_launcher = _DynamicMoEW4A8Launch(
            dyn_kernel, k=K, n=n, w1_n=w1_n, num_topk=int(top_k)
        )
        weight_dtype = cutlass.Float4E2M1FN
        fake_ptr_u8 = lambda: make_ptr(cutlass.Uint8, 16, cute.AddressSpace.gmem, assumed_align=16)
        fake_ptr_u32 = lambda: make_ptr(cutlass.Uint32, 16, cute.AddressSpace.gmem, assumed_align=16)
        fake_ptr_i32 = lambda: make_ptr(cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4)
        fake_i32 = lambda shape: cute.runtime.make_fake_compact_tensor(cutlass.Int32, shape, assumed_align=4)
        fake_f32 = lambda shape: cute.runtime.make_fake_compact_tensor(cutlass.Float32, shape, assumed_align=4)
        b_w13_fake = cute.runtime.make_fake_compact_tensor(
            weight_dtype, (w1_n, K, E), stride_order=(1, 0, 2), assumed_align=16
        )
        b_down_fake = cute.runtime.make_fake_compact_tensor(
            weight_dtype, (K, n, E), stride_order=(1, 0, 2), assumed_align=16
        )

        compiled_dyn = b12x_compile(
            dyn_launcher,
            make_ptr(cutlass.BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(ids_cutlass, ids_align, cute.AddressSpace.gmem, assumed_align=ids_align),
            make_ptr(cutlass.Float32, 4, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(weight_dtype, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Float8E4M3FN, 16, cute.AddressSpace.gmem, assumed_align=16),
            fake_ptr_u8(),
            fake_ptr_u8(),
            fake_ptr_u32(),
            fake_i32((1,)),
            fake_i32((1,)),
            fake_i32((1,)),
            fake_i32((1,)),
            fake_i32((1,)),
            fake_i32((1,)),
            fake_i32((1,)),
            fake_ptr_i32(),
            fake_ptr_i32(),
            fake_ptr_i32(),
            fake_ptr_i32(),
            fake_ptr_i32(),
            fake_ptr_i32(),
            fake_ptr_i32(),
            b_w13_fake,
            make_ptr(cutlass.Float8E4M3FN, 16, cute.AddressSpace.gmem, assumed_align=16),
            b_down_fake,
            make_ptr(cutlass.Float8E4M3FN, 16, cute.AddressSpace.gmem, assumed_align=16),
            fake_ptr_u8(),
            fake_ptr_u8(),
            fake_ptr_u8(),
            fake_ptr_u8(),
            fake_ptr_u32(),
            fake_ptr_u32(),
            fake_ptr_u32(),
            fake_ptr_u32(),
            fake_i32((E,)),
            fake_i32((E,)),
            fake_i32((E + 1,)),
            fake_f32((E,)),
            fake_f32((E,)),
            fake_f32((E,)),
            fake_f32((E,)),
            make_ptr(cutlass.BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
            fake_ptr_i32(),
            make_ptr(cutlass.Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            compile_stream,
            fake_ptr_u8(),
            make_ptr(cutlass.Float16, 16, cute.AddressSpace.gmem, assumed_align=16),
            compile_spec=KernelCompileSpec.from_fields(
                "b12x.exl3_mcg_mxfp8.dynamic_moe",
                1,
                ("tile_m", tile_m),
                ("fc1_bits", int(fc1_bits)),
                ("fc2_bits", int(fc2_bits)),
                ("activation", str(activation)),
                ("fast_math", int(bool(fast_math))),
                ("broadcast_svh", int(bool(broadcast_svh))),
                ("ids_i64", int(ids_dtype == torch.int64)),
                ("experts", E),
                ("hidden", K),
                ("intermediate", n),
                ("top_k", int(top_k)),
            ),
            dsl_compile_options=OptLevel(2),
        )

    launches = Exl3McgMxfp8Launches(
        input_rot=compiled_rot,
        dynamic_moe=compiled_dyn,
        num_experts=E,
        hidden_size=K,
        intermediate_size=n,
        top_k=int(top_k),
        fc1_bits=int(fc1_bits),
        fc2_bits=int(fc2_bits),
        activation=str(activation),
        broadcast_svh=bool(broadcast_svh),
        ids_dtype=ids_dtype,
        tile_m=int(tile_m),
        reserve_sms=int(reserve_sms),
        fast_math=bool(fast_math),
    )
    return launches


def compile_exl3_mcg_mxfp8_matrix(
    *,
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    fc1_bits: int,
    fc2_bits: int,
    activation: str,
    device: torch.device,
    reserve_sms: int = 0,
    fast_math: bool = False,
) -> tuple[tuple[torch.dtype, bool, Exl3McgMxfp8Launches], ...]:
    return tuple(
        (
            ids_dtype,
            broadcast_svh,
            compile_exl3_mcg_mxfp8_prefill(
                num_experts=num_experts,
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                top_k=top_k,
                fc1_bits=fc1_bits,
                fc2_bits=fc2_bits,
                activation=activation,
                broadcast_svh=broadcast_svh,
                ids_dtype=ids_dtype,
                device=device,
                reserve_sms=reserve_sms,
                fast_math=fast_math,
            ),
        )
        for ids_dtype in (torch.int32, torch.int64)
        for broadcast_svh in (False, True)
    )


def _resolve_stream(
    stream: cuda.CUstream | torch.cuda.Stream | int | None,
    device: torch.device,
) -> tuple[cuda.CUstream, torch.cuda.Stream | None]:
    if stream is None:
        if device.type == "cuda":
            cur = torch.cuda.current_stream(device)
            return cuda.CUstream(int(cur.cuda_stream)), cur
        return current_cuda_stream(), None
    if isinstance(stream, torch.cuda.Stream):
        if device.type == "cuda" and stream.device != device:
            raise ValueError(
                f"EXL3 MCG MXFP8 explicit stream device {stream.device} != input device {device}"
            )
        raw = int(stream.cuda_stream)
        return cuda.CUstream(raw), stream
    raw = int(stream)
    cu_stream = stream if isinstance(stream, cuda.CUstream) else cuda.CUstream(raw)
    if device.type == "cuda":
        cur = torch.cuda.current_stream(device)
        if raw == int(cur.cuda_stream):
            return cu_stream, cur
    return cu_stream, torch.cuda.ExternalStream(raw, device=device)


def run_exl3_mcg_mxfp8_prefill(
    launches: Exl3McgMxfp8Launches,
    buffers: Exl3McgMxfp8Buffers,
    *,
    x: torch.Tensor,
    w13_flat: torch.Tensor,
    w2_flat: torch.Tensor,
    gate_suh: torch.Tensor,
    intermediate_rotations: torch.Tensor,
    down_svh: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    output: torch.Tensor,
    stream: cuda.CUstream | torch.cuda.Stream | int | None = None,
) -> torch.Tensor:
    if output.dtype != torch.bfloat16:
        raise TypeError(
            f"EXL3 MCG MXFP8 prefill requires a bfloat16 output buffer, got {output.dtype}"
        )
    if x.ndim != 2 or x.dtype != torch.bfloat16 or not x.is_contiguous() or x.data_ptr() % 16:
        raise ValueError(
            "EXL3 MCG MXFP8 prefill requires contiguous 16B-aligned rank-2 bfloat16 input"
        )
    m, k = int(x.shape[0]), int(x.shape[1])
    if m == 0:
        return output
    if k != launches.hidden_size:
        raise ValueError(
            f"EXL3 MCG MXFP8 input hidden_size {k} != compiled {launches.hidden_size}"
        )
    if (
        output.ndim != 2
        or output.device != x.device
        or not output.is_contiguous()
        or output.data_ptr() % 16
        or int(output.shape[1]) != k
        or int(output.shape[0]) < m
    ):
        raise ValueError(
            f"EXL3 MCG MXFP8 output must be contiguous 16B-aligned bfloat16[>={m}, {k}] on {x.device}"
        )
    routed_rows = m * launches.top_k
    ids_align = 4 if launches.ids_dtype == torch.int32 else 8
    if (
        topk_ids.dtype != launches.ids_dtype
        or topk_ids.device != x.device
        or not topk_ids.is_contiguous()
        or topk_ids.data_ptr() % ids_align
        or topk_ids.numel() != routed_rows
    ):
        raise ValueError(
            f"EXL3 MCG MXFP8 topk_ids must be contiguous aligned {launches.ids_dtype}[{routed_rows}] on {x.device}"
        )
    if (
        topk_weights.dtype != torch.float32
        or topk_weights.device != x.device
        or not topk_weights.is_contiguous()
        or topk_weights.data_ptr() % 4
        or topk_weights.numel() != routed_rows
    ):
        raise ValueError(
            f"EXL3 MCG MXFP8 topk_weights must be contiguous aligned float32[{routed_rows}] on {x.device}"
        )
    expected_w13_u32 = (
        launches.num_experts
        * 2
        * (launches.hidden_size // 16)
        * (launches.intermediate_size // 16)
        * 8
        * launches.fc1_bits
    )
    expected_w2_u32 = (
        launches.num_experts
        * (launches.intermediate_size // 16)
        * (launches.hidden_size // 16)
        * 8
        * launches.fc2_bits
    )
    if int(w13_flat.numel()) != expected_w13_u32:
        raise ValueError(
            f"EXL3 MCG MXFP8 w13 payload has {w13_flat.numel()} i32 words, "
            f"expected {expected_w13_u32} for fc1_bits={launches.fc1_bits}"
        )
    if int(w2_flat.numel()) != expected_w2_u32:
        raise ValueError(
            f"EXL3 MCG MXFP8 w2 payload has {w2_flat.numel()} i32 words, "
            f"expected {expected_w2_u32} for fc2_bits={launches.fc2_bits}"
        )
    if int(gate_suh.numel()) != launches.hidden_size:
        raise ValueError(
            f"EXL3 MCG MXFP8 gate_suh has {gate_suh.numel()} elements, "
            f"expected {launches.hidden_size}"
        )
    expected_down_svh = (
        launches.hidden_size
        if launches.broadcast_svh
        else launches.num_experts * launches.hidden_size
    )
    if int(down_svh.numel()) != expected_down_svh:
        raise ValueError(
            f"EXL3 MCG MXFP8 down_svh has {down_svh.numel()} elements, "
            f"expected {expected_down_svh} (broadcast_svh={launches.broadcast_svh})"
        )
    expected_inter_rot = launches.num_experts * 3 * launches.intermediate_size
    if int(intermediate_rotations.numel()) != expected_inter_rot:
        raise ValueError(
            f"EXL3 MCG MXFP8 intermediate_rotations has {intermediate_rotations.numel()} elements, "
            f"expected {expected_inter_rot}"
        )
    cu_stream, torch_stream = _resolve_stream(stream, x.device)
    active_mac = effective_cooperative_sms(
        x.device,
        reserve_sms=int(getattr(launches, "reserve_sms", 0)),
        stream=cu_stream,
    )
    ids_cutlass = cutlass.Int32 if launches.ids_dtype == torch.int32 else cutlass.Int64

    def _gptr(dtype, t, align=16):
        return make_ptr(dtype, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=align)

    dev_ctx = (
        torch.cuda.device(x.device)
        if x.device.type == "cuda"
        else contextlib.nullcontext()
    )
    with dev_ctx:
        # Reset aliased arena control/barrier scalars & queues on the executing stream (CUDA-graph safe).
        if torch_stream is None:
            buffers.ctrl_zero_region.zero_()
        else:
            with torch.cuda.stream(torch_stream):
                buffers.ctrl_zero_region.zero_()

        # 1. Input boundary: H128(fp16(x) * gate_suh) -> x_rot [M, H] bf16
        launches.input_rot(
            _gptr(cutlass.BFloat16, x),
            _gptr(cutlass.Float16, gate_suh),
            _gptr(cutlass.BFloat16, buffers.x_rot),
            m,
            cu_stream,
        )

        # 2. Route + MXFP8-A quant + Phase1 (FC1 + H128 + SiTU + H128 + MXFP8) + Phase2 (FC2 + H128*down_svh + scatter).
        # The dynamic frontend clears scatter_output[:m] itself before atomic accumulation.
        scatter_bf16 = output[:m]
        weight_dtype = cutlass.Float4E2M1FN
        launches.dynamic_moe(
            _gptr(cutlass.BFloat16, buffers.x_rot),
            _gptr(ids_cutlass, topk_ids, ids_align),
            _gptr(cutlass.Float32, topk_weights, 4),
            _gptr(weight_dtype, buffers.packed_a),
            _gptr(cutlass.Float8E4M3FN, buffers.scale_flat),
            _gptr(cutlass.Uint8, buffers.packed_a),
            _gptr(cutlass.Uint8, buffers.scale_flat),
            _gptr(cutlass.Uint32, buffers.intermediate_u32),
            buffers.barrier_count,
            buffers.barrier_epoch,
            buffers.pair_head,
            buffers.producers_done,
            buffers.all_pub,
            buffers.task_head,
            buffers.task_tail,
            _gptr(cutlass.Int32, buffers.task_ready, 4),
            _gptr(cutlass.Int32, buffers.task_expert, 4),
            _gptr(cutlass.Int32, buffers.task_m_tile, 4),
            _gptr(cutlass.Int32, buffers.task_slice_begin, 4),
            _gptr(cutlass.Int32, buffers.task_slice_count, 4),
            _gptr(cutlass.Int32, buffers.task_valid_rows, 4),
            _gptr(cutlass.Int32, buffers.tile_write_count, 4),
            _gptr(weight_dtype, buffers.dummy_w13),
            _gptr(cutlass.Float8E4M3FN, buffers.scale_flat),
            _gptr(weight_dtype, buffers.dummy_w2),
            _gptr(cutlass.Float8E4M3FN, buffers.scale_flat),
            _gptr(cutlass.Uint8, buffers.scale_flat),
            _gptr(cutlass.Uint8, buffers.scale_flat),
            _gptr(cutlass.Uint8, buffers.scale_flat),
            _gptr(cutlass.Uint8, buffers.scale_flat),
            _gptr(cutlass.Uint32, w13_flat),
            _gptr(cutlass.Uint32, buffers.sentinel_u32, 4),
            _gptr(cutlass.Uint32, w2_flat),
            _gptr(cutlass.Uint32, buffers.sentinel_u32, 4),
            buffers.row_counts,
            buffers.expert_write_rows,
            buffers.expert_tile_base,
            buffers.ones,
            buffers.ones,
            buffers.ones,
            buffers.ones,
            _gptr(cutlass.BFloat16, scatter_bf16, 4),
            _gptr(cutlass.Int32, buffers.token_map, 4),
            _gptr(cutlass.Float32, buffers.token_weights, 4),
            m,
            routed_rows,
            m,
            buffers.rows_padded,
            buffers.max_tasks,
            buffers.phys_tiles,
            active_mac,
            cu_stream,
            _gptr(cutlass.Uint8, down_svh),
            _gptr(cutlass.Float16, intermediate_rotations),
        )
    return output
