"""PTX and >2^31-element CUDA regression tests for Int64 offsets in b12x W4A16 MoE."""

from __future__ import annotations

from pathlib import Path
import re

import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import Int32, Int64, Uint32
import pytest
import torch

from b12x._lib.intrinsics.atomics import st_shared_i32
from b12x._lib.intrinsics.memory import (
    get_ptr_as_int64,
    ld_shared_v4_u32,
    shared_ptr_to_u32,
    st_global_v4_u32,
)
from b12x.moe._shared.kernels.w4a16.kernel.fused import W4A16FusedMoeKernel
from b12x.moe._shared.kernels.w4a16.kernel.gemm import W4A16GemmKernel

from ..conftest import require_b12x

_REQUIRE_OVER_4G_VRAM_BYTES = 8 * (1 << 30)
_SIGNED_ELEM_WIDEN_RE = re.compile(r"\bmul\.wide\.s32\s+%rd\d+,\s+%r\d+,\s+(?:2|4);")
_SIGNED_BF16_WIDEN_RE = re.compile(r"\bmul\.wide\.s32\s+%rd\d+,\s+%r\d+,\s+2;")
_WIDE_STRIDE_MUL_RE = re.compile(
    r"\bmul\.wide\.[su]32\s+%rd\d+,\s+%r\d+,\s+(?!2;|4;)\d+;"
)


def _make_fused_kernel(
    *,
    intermediate_size: int = 4096,
    hidden_size: int = 1024,
    top_k: int = 8,
    activation: str = "silu",
    element_dtype: str = "bf16",
    activation_vector_elements: int = 8,
) -> W4A16FusedMoeKernel:
    kernel = W4A16FusedMoeKernel(
        size_m=32,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_experts=8,
        top_k=top_k,
        activation=activation,
        apply_router_weight_on_input=False,
        zero_fc2_output=True,
        fc1_tile_n=128,
        fc1_tile_k=64,
        fc2_tile_n=128,
        fc2_tile_k=64,
        moe_block_size=16,
        max_m_blocks=16,
        element_dtype=element_dtype,
        weight_layout="packed",
        scale_format="e4m3_k16",
    )
    kernel.activation_vector_elements = int(activation_vector_elements)
    return kernel


def _make_packed_gemm(
    *,
    size_n: int = 4096,
    size_k: int = 4096,
    num_experts: int = 512,
) -> W4A16GemmKernel:
    return W4A16GemmKernel(
        size_m=32,
        size_n=size_n,
        size_k=size_k,
        num_experts=num_experts,
        top_k=8,
        mul_topk_weights=False,
        tile_n=128,
        tile_k=64,
        moe_block_size=16,
        max_m_blocks=16,
        element_dtype="bf16",
        weight_layout="packed",
        scale_format="e4m3_k16",
        dual_a=False,
    )


def _make_trellis_dual_a_gemm(
    *,
    size_n: int = 4096,
    size_k: int = 4096,
    num_experts: int = 16,
) -> W4A16GemmKernel:
    return W4A16GemmKernel(
        size_m=32,
        size_n=size_n,
        size_k=size_k,
        num_experts=num_experts,
        top_k=8,
        mul_topk_weights=False,
        tile_n=128,
        tile_k=64,
        moe_block_size=16,
        max_m_blocks=16,
        element_dtype="bf16",
        weight_layout="trellis_t256",
        scale_format="e4m3_k32",
        w13_layout="trellis_t256_proj",
        dual_a=True,
    )


class _ActivationHarness:
    def __init__(self, fused_kernel: W4A16FusedMoeKernel):
        self.fused = fused_kernel

    @cute.kernel
    def kernel(
        self,
        fc1_flat: cute.Tensor,
        act_flat: cute.Tensor,
        rot_flat: cute.Tensor,
        active_m: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        self.fused._run_activation(
            fc1_flat,
            act_flat,
            rot_flat,
            Int32(tidx),
            Int32(bidx),
            Int32(gdim),
            active_m,
        )

    @cute.jit
    def __call__(
        self,
        fc1_flat: cute.Tensor,
        act_flat: cute.Tensor,
        rot_flat: cute.Tensor,
        active_m: Int32,
        grid_x: Int32,
    ):
        self.kernel(fc1_flat, act_flat, rot_flat, active_m).launch(
            grid=(grid_x, 1, 1),
            block=(self.fused.cta_threads, 1, 1),
        )

    @cute.kernel
    def zero_fc2_kernel(
        self,
        fc2_flat: cute.Tensor,
        active_m: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        self.fused._zero_fc2_output(
            fc2_flat,
            Int32(tidx),
            Int32(bidx),
            Int32(gdim),
            active_m,
        )

    @cute.jit
    def run_zero_fc2(
        self,
        fc2_flat: cute.Tensor,
        active_m: Int32,
        grid_x: Int32,
    ):
        self.zero_fc2_kernel(fc2_flat, active_m).launch(
            grid=(grid_x, 1, 1),
            block=(self.fused.cta_threads, 1, 1),
        )


class _ActivationAmaxHarness:
    def __init__(self, fused_kernel: W4A16FusedMoeKernel):
        self.fused = fused_kernel

    @cute.kernel
    def kernel(
        self,
        a_bf16_flat: cute.Tensor,
        activated_bf16_flat: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        activation_amax_flat: cute.Tensor,
        layer_idx: Int32,
        active_m: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class Storage:
            words: cute.struct.Align[cute.struct.MemRange[Uint32, 64], 128]

        storage = smem.allocate(Storage)
        smem_base = shared_ptr_to_u32(storage.words.data_ptr())
        self.fused._collect_activation_amax_epilogue(
            a_bf16_flat,
            activated_bf16_flat,
            packed_route_indices,
            block_expert_ids,
            packed_route_count,
            activation_amax_flat,
            layer_idx,
            smem_base,
            Int32(tidx),
            Int32(bidx),
            Int32(gdim),
            active_m,
        )

    @cute.jit
    def __call__(
        self,
        a_bf16_flat: cute.Tensor,
        activated_bf16_flat: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        activation_amax_flat: cute.Tensor,
        layer_idx: Int32,
        active_m: Int32,
        grid_x: Int32,
    ):
        self.kernel(
            a_bf16_flat,
            activated_bf16_flat,
            packed_route_indices,
            block_expert_ids,
            packed_route_count,
            activation_amax_flat,
            layer_idx,
            active_m,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(self.fused.cta_threads, 1, 1),
        )


class _GemmOffsetsAndStageHarness:
    def __init__(self, gemm_kernel: W4A16GemmKernel):
        self.gemm = gemm_kernel

    @cute.kernel
    def offsets_kernel(
        self,
        out_i64: cute.Tensor,
        expert_idx: Int32,
        output_n_tile: Int32,
        tile_idx: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        tid = Int32(tidx)
        (
            _a_gl_stride,
            b_gl_stride,
            s_gl_stride,
            scales_expert_off,
            b_gl_rd_base,
            _a_gl_rd_row,
            _a_gl_rd_col0,
            _a_sh_wr,
            _a_rows_per_iter,
            _b_sh_rd,
            _s_sh_rd,
        ) = self.gemm._tile_stream_offsets(tid, expert_idx, output_n_tile)
        if tid == Int32(0):
            b_src_int4 = b_gl_rd_base + Int64(tile_idx) * Int64(
                self.gemm.cta_k_blocks
            ) * Int64(b_gl_stride)
            s_k_group = tile_idx * Int32(self.gemm.s_tb_groups)
            s_n_group = Int32(self.gemm.s_sh_stride) * output_n_tile
            s_src_int4 = (
                scales_expert_off
                + Int64(s_gl_stride) * Int64(s_k_group)
                + Int64(s_n_group)
            )
            out_i64[Int32(0)] = b_gl_rd_base
            out_i64[Int32(1)] = scales_expert_off
            out_i64[Int32(2)] = b_src_int4 * Int64(4)
            out_i64[Int32(3)] = s_src_int4 * Int64(4)

    @cute.jit
    def run_offsets(
        self,
        out_i64: cute.Tensor,
        expert_idx: Int32,
        output_n_tile: Int32,
        tile_idx: Int32,
    ):
        self.offsets_kernel(out_i64, expert_idx, output_n_tile, tile_idx).launch(
            grid=(1, 1, 1),
            block=(self.gemm.cta_threads, 1, 1),
        )

    @cute.kernel
    def stage_a_kernel(
        self,
        a_bf16_flat: cute.Tensor,
        a_alt_bf16_flat: cute.Tensor,
        out_u32: cute.Tensor,
        route_index: Int32,
        tile_idx: Int32,
        output_n_tile: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        tid = Int32(tidx)
        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class Storage:
            words: cute.struct.Align[
                cute.struct.MemRange[Uint32, self.gemm.shared_words],
                1024,
            ]

        storage = smem.allocate(Storage)
        smem_base = shared_ptr_to_u32(storage.words.data_ptr())
        if tid < Int32(self.gemm.moe_block_size):
            st_shared_i32(
                smem_base + Int32(self.gemm.sh_rd_route_off * 16) + tid * Int32(4),
                route_index,
            )
        cute.arch.sync_threads()
        (
            a_gl_stride,
            _b_gl_stride,
            _s_gl_stride,
            _scales_expert_off,
            _b_gl_rd_base,
            a_gl_rd_row,
            a_gl_rd_col0,
            a_sh_wr,
            a_rows_per_iter,
            _b_sh_rd,
            _s_sh_rd,
        ) = self.gemm._tile_stream_offsets(tid, Int32(0), output_n_tile)
        self.gemm._stage_a_tile_async(
            a_bf16_flat,
            a_alt_bf16_flat,
            smem_base,
            Int32(0),
            tile_idx,
            Int32(1),
            a_gl_stride,
            a_gl_rd_row,
            a_gl_rd_col0,
            a_sh_wr,
            a_rows_per_iter,
            output_n_tile,
        )
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()
        if a_gl_rd_row == Int32(0):
            a_src_smem = self.gemm._int4_addr(
                smem_base,
                Int32(self.gemm.sh_a_off)
                + self.gemm._activation_smem_permuted_offset(a_sh_wr),
            )
            v0, v1, v2, v3 = ld_shared_v4_u32(a_src_smem)
            st_global_v4_u32(
                get_ptr_as_int64(out_u32, Int64(a_gl_rd_col0) * Int64(4)),
                v0,
                v1,
                v2,
                v3,
            )

    @cute.jit
    def run_stage_a(
        self,
        a_bf16_flat: cute.Tensor,
        a_alt_bf16_flat: cute.Tensor,
        out_u32: cute.Tensor,
        route_index: Int32,
        tile_idx: Int32,
        output_n_tile: Int32,
    ):
        self.stage_a_kernel(
            a_bf16_flat,
            a_alt_bf16_flat,
            out_u32,
            route_index,
            tile_idx,
            output_n_tile,
        ).launch(
            grid=(1, 1, 1),
            block=(self.gemm.cta_threads, 1, 1),
        )

    @cute.kernel
    def stage_k_kernel(
        self,
        a_bf16_flat: cute.Tensor,
        a_alt_bf16_flat: cute.Tensor,
        b_i32_flat: cute.Tensor,
        scales_i32_flat: cute.Tensor,
        expert_idx: Int32,
        output_n_tile: Int32,
        tile_idx: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        tid = Int32(tidx)
        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class Storage:
            words: cute.struct.Align[
                cute.struct.MemRange[Uint32, self.gemm.shared_words],
                1024,
            ]

        storage = smem.allocate(Storage)
        smem_base = shared_ptr_to_u32(storage.words.data_ptr())
        (
            a_gl_stride,
            b_gl_stride,
            s_gl_stride,
            scales_expert_off,
            b_gl_rd_base,
            a_gl_rd_row,
            a_gl_rd_col0,
            a_sh_wr,
            a_rows_per_iter,
            _b_sh_rd,
            _s_sh_rd,
        ) = self.gemm._tile_stream_offsets(tid, expert_idx, output_n_tile)
        self.gemm._stage_k_tile_async(
            a_bf16_flat,
            a_alt_bf16_flat,
            b_i32_flat,
            scales_i32_flat,
            smem_base,
            tid,
            Int32(0),
            tile_idx,
            Int32(1),
            a_gl_stride,
            b_gl_stride,
            s_gl_stride,
            scales_expert_off,
            b_gl_rd_base,
            a_gl_rd_row,
            a_gl_rd_col0,
            a_sh_wr,
            a_rows_per_iter,
            output_n_tile,
            expert_idx,
            0,
            Int32(0),
            Int32(1),
        )

    @cute.jit
    def run_stage_k(
        self,
        a_bf16_flat: cute.Tensor,
        a_alt_bf16_flat: cute.Tensor,
        b_i32_flat: cute.Tensor,
        scales_i32_flat: cute.Tensor,
        expert_idx: Int32,
        output_n_tile: Int32,
        tile_idx: Int32,
    ):
        self.stage_k_kernel(
            a_bf16_flat,
            a_alt_bf16_flat,
            b_i32_flat,
            scales_i32_flat,
            expert_idx,
            output_n_tile,
            tile_idx,
        ).launch(
            grid=(1, 1, 1),
            block=(self.gemm.cta_threads, 1, 1),
        )


def _compile_and_read_ptx(tmp_path: Path, fn, *args) -> str:
    major, minor = torch.cuda.get_device_capability()
    arch = f"sm_{major}{minor}a"
    compiled = cute.compile(
        fn,
        *args,
        options=f"--gpu-arch {arch} --keep-ptx --dump-dir {tmp_path}",
    )
    ptx = getattr(compiled, "__ptx__", None)
    if ptx:
        return ptx
    ptx_files = sorted(tmp_path.glob("*.ptx"))
    assert ptx_files, "expected CuTe-DSL --keep-ptx to emit at least one .ptx file"
    return "\n".join(p.read_text() for p in ptx_files)


@pytest.mark.parametrize(
    ("case_name", "activation", "element_dtype", "vec_elems"),
    [
        ("vec8_swiglu", "silu", "bf16", 8),
        ("vec2_swiglu", "silu", "bf16", 2),
        ("scalar_fp16_swiglu", "silu", "fp16", 8),
        ("scalar_relu2", "relu2", "bf16", 8),
    ],
)
def test_fused_activation_ptx_uses_64bit_loop_and_offsets(
    tmp_path: Path,
    case_name: str,
    activation: str,
    element_dtype: str,
    vec_elems: int,
):
    require_b12x()
    dtype = torch.float16 if element_dtype == "fp16" else torch.bfloat16
    fused = _make_fused_kernel(
        activation=activation,
        element_dtype=element_dtype,
        activation_vector_elements=vec_elems,
    )
    harness = _ActivationHarness(fused)
    fc1 = torch.empty((64,), dtype=dtype, device="cuda")
    act = torch.empty((64,), dtype=dtype, device="cuda")
    rot = torch.empty((64,), dtype=torch.float16, device="cuda")
    ptx = _compile_and_read_ptx(
        tmp_path,
        harness,
        cute.runtime.from_dlpack(fc1, assumed_align=16),
        cute.runtime.from_dlpack(act, assumed_align=16),
        cute.runtime.from_dlpack(rot, assumed_align=16),
        Int32(1),
        Int32(1),
    )
    assert re.search(r"\bsetp\.(?:ge|lt|gt|le)\.[su]64\b", ptx), (
        f"{case_name}: expected 64-bit loop bound comparison in PTX"
    )
    assert _WIDE_STRIDE_MUL_RE.search(ptx), (
        f"{case_name}: expected 64-bit widening stride multiply for active_m * top_k * stride"
    )
    assert re.search(r"\bshl\.b64\b", ptx), (
        f"{case_name}: expected 64-bit element-to-byte shift in activation PTX"
    )
    assert not _SIGNED_ELEM_WIDEN_RE.search(ptx), (
        f"{case_name}: unexpected signed 32-bit element-to-byte widening in activation PTX"
    )


def test_fused_zero_fc2_output_ptx_uses_64bit_loop(tmp_path: Path):
    require_b12x()
    fused = _make_fused_kernel(hidden_size=4096, top_k=8)
    harness = _ActivationHarness(fused)
    fc2 = torch.empty((64,), dtype=torch.bfloat16, device="cuda")
    ptx = _compile_and_read_ptx(
        tmp_path,
        harness.run_zero_fc2,
        cute.runtime.from_dlpack(fc2, assumed_align=16),
        Int32(1),
        Int32(1),
    )
    assert re.search(r"\bsetp\.(?:ge|lt|gt|le)\.[su]64\b", ptx)
    assert _WIDE_STRIDE_MUL_RE.search(ptx)
    assert re.search(r"\bshl\.b64\b", ptx)
    assert not _SIGNED_ELEM_WIDEN_RE.search(ptx)


def test_fused_collect_activation_amax_ptx_uses_64bit_offsets(tmp_path: Path):
    require_b12x()
    fused = _make_fused_kernel(hidden_size=4096, intermediate_size=4096, top_k=8)
    harness = _ActivationAmaxHarness(fused)
    a_small = torch.empty((64,), dtype=torch.bfloat16, device="cuda")
    act_small = torch.empty((64,), dtype=torch.bfloat16, device="cuda")
    i32_small = torch.empty((16,), dtype=torch.int32, device="cuda")
    f32_small = torch.empty((16,), dtype=torch.float32, device="cuda")
    ptx = _compile_and_read_ptx(
        tmp_path,
        harness,
        cute.runtime.from_dlpack(a_small, assumed_align=16),
        cute.runtime.from_dlpack(act_small, assumed_align=16),
        cute.runtime.from_dlpack(i32_small, assumed_align=4),
        cute.runtime.from_dlpack(i32_small, assumed_align=4),
        cute.runtime.from_dlpack(i32_small, assumed_align=4),
        cute.runtime.from_dlpack(f32_small, assumed_align=4),
        Int32(0),
        Int32(1),
        Int32(1),
    )
    assert _WIDE_STRIDE_MUL_RE.search(ptx), (
        "expected 64-bit widening row-stride multiply in _collect_activation_amax_epilogue PTX"
    )
    assert re.search(r"\bshl\.b64\b", ptx), (
        "expected 64-bit element-to-byte shift in _collect_activation_amax_epilogue PTX"
    )
    assert not _SIGNED_BF16_WIDEN_RE.search(ptx), (
        "unexpected signed 32-bit BF16 element-to-byte widening in _collect_activation_amax_epilogue PTX"
    )


def test_fused_collect_activation_amax_executes_past_2pow31_elements():
    """Run _collect_activation_amax_epilogue on a >4.0 GiB (>2^31-element) activated buffer."""
    require_b12x()
    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes < _REQUIRE_OVER_4G_VRAM_BYTES:
        pytest.skip(
            f"requires at least 8 GiB free GPU memory, got {free_bytes / (1 << 30):.2f} GiB"
        )

    hidden = 128
    intermediate = 4096
    top_k = 8
    # 65,537 * 8 = 524,296 live routes; activated has 524,296 * 4096 = 2,147,516,416 (> 2^31) elements.
    active_m = 65_537
    live_routes = active_m * top_k
    route_high = 524_289
    token_high = route_high // top_k
    assert live_routes * intermediate > (1 << 31)
    assert route_high * intermediate > (1 << 31)

    fused = _make_fused_kernel(
        hidden_size=hidden,
        intermediate_size=intermediate,
        top_k=top_k,
        activation="silu",
        element_dtype="bf16",
    )
    harness = _ActivationAmaxHarness(fused)

    a_bf16 = None
    activated_bf16 = None
    try:
        a_bf16 = torch.zeros((active_m, hidden), dtype=torch.bfloat16, device="cuda")
        activated_bf16 = torch.zeros(
            (live_routes, intermediate), dtype=torch.bfloat16, device="cuda"
        )
        a_bf16[0, 17] = torch.tensor(1.25, dtype=torch.bfloat16, device="cuda")
        a_bf16[token_high, 100] = torch.tensor(
            -7.25, dtype=torch.bfloat16, device="cuda"
        )
        activated_bf16[0, 33] = torch.tensor(2.5, dtype=torch.bfloat16, device="cuda")
        activated_bf16[route_high, 3000] = torch.tensor(
            -11.5, dtype=torch.bfloat16, device="cuda"
        )

        packed_route_indices = torch.full(
            (fused.moe_block_size,), -1, dtype=torch.int32, device="cuda"
        )
        packed_route_indices[0] = 0
        packed_route_indices[1] = route_high
        target_expert = 3
        block_expert_ids = torch.tensor(
            [target_expert], dtype=torch.int32, device="cuda"
        )
        packed_route_count = torch.tensor([2], dtype=torch.int32, device="cuda")
        layer_idx = 1
        activation_amax = torch.zeros(
            (2 * fused.num_experts * 2,), dtype=torch.float32, device="cuda"
        )

        compiled = cute.compile(
            harness,
            cute.runtime.from_dlpack(a_bf16.view(-1), assumed_align=16),
            cute.runtime.from_dlpack(activated_bf16.view(-1), assumed_align=16),
            cute.runtime.from_dlpack(packed_route_indices, assumed_align=4),
            cute.runtime.from_dlpack(block_expert_ids, assumed_align=4),
            cute.runtime.from_dlpack(packed_route_count, assumed_align=4),
            cute.runtime.from_dlpack(activation_amax, assumed_align=4),
            Int32(layer_idx),
            Int32(active_m),
            Int32(fused.num_experts),
        )
        compiled(
            cute.runtime.from_dlpack(a_bf16.view(-1), assumed_align=16),
            cute.runtime.from_dlpack(activated_bf16.view(-1), assumed_align=16),
            cute.runtime.from_dlpack(packed_route_indices, assumed_align=4),
            cute.runtime.from_dlpack(block_expert_ids, assumed_align=4),
            cute.runtime.from_dlpack(packed_route_count, assumed_align=4),
            cute.runtime.from_dlpack(activation_amax, assumed_align=4),
            Int32(layer_idx),
            Int32(active_m),
            Int32(fused.num_experts),
        )
        torch.cuda.synchronize()

        expected = torch.zeros_like(activation_amax)
        base = (layer_idx * fused.num_experts + target_expert) * 2
        expected[base + 0] = 7.25
        expected[base + 1] = 11.5
        assert torch.equal(activation_amax, expected)
    finally:
        del a_bf16, activated_bf16
        torch.cuda.empty_cache()


@pytest.mark.parametrize(
    ("case_name", "element_dtype", "vec_elems"),
    [
        ("vec8_swiglu", "bf16", 8),
        ("vec2_swiglu", "bf16", 2),
        ("scalar_fp16_swiglu", "fp16", 8),
    ],
)
def test_fused_activation_executes_past_2pow31_elements(
    case_name: str,
    element_dtype: str,
    vec_elems: int,
):
    """Run W4A16FusedMoeKernel._run_activation on a >4.0 GiB (>2^31-element) FC1 buffer."""
    require_b12x()
    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes < _REQUIRE_OVER_4G_VRAM_BYTES:
        pytest.skip(
            f"requires at least 8 GiB free GPU memory, got {free_bytes / (1 << 30):.2f} GiB"
        )

    dtype = torch.float16 if element_dtype == "fp16" else torch.bfloat16
    intermediate = 4096
    top_k = 8
    # 32769 * 8 = 262,152 routed rows; fc1 has 262,152 * 8192 = 2,147,549,184 (> 2^31) elements.
    active_m = 32769
    routed_rows = active_m * top_k
    assert routed_rows * (2 * intermediate) > (1 << 31)

    fused = _make_fused_kernel(
        intermediate_size=intermediate,
        top_k=top_k,
        activation="silu",
        element_dtype=element_dtype,
        activation_vector_elements=vec_elems,
    )
    harness = _ActivationHarness(fused)

    fc1 = None
    act = None
    rot = None
    try:
        fc1 = torch.zeros((routed_rows, 2 * intermediate), dtype=dtype, device="cuda")
        act = torch.zeros((routed_rows, intermediate), dtype=dtype, device="cuda")
        rot = torch.empty((16,), dtype=torch.float16, device="cuda")

        # Populate row 0 and the final row (whose element offset exceeds 2^31).
        gate_row0 = torch.linspace(
            -1.5, 1.5, intermediate, dtype=torch.float32, device="cuda"
        ).to(dtype)
        up_row0 = torch.linspace(
            0.5, 2.0, intermediate, dtype=torch.float32, device="cuda"
        ).to(dtype)
        gate_last = torch.linspace(
            -2.0, 2.5, intermediate, dtype=torch.float32, device="cuda"
        ).to(dtype)
        up_last = torch.linspace(
            -1.0, 1.5, intermediate, dtype=torch.float32, device="cuda"
        ).to(dtype)

        fc1[0, :intermediate].copy_(gate_row0)
        fc1[0, intermediate:].copy_(up_row0)
        fc1[-1, :intermediate].copy_(gate_last)
        fc1[-1, intermediate:].copy_(up_last)

        compiled = cute.compile(
            harness,
            cute.runtime.from_dlpack(fc1.view(-1), assumed_align=16),
            cute.runtime.from_dlpack(act.view(-1), assumed_align=16),
            cute.runtime.from_dlpack(rot, assumed_align=16),
            Int32(active_m),
            Int32(256),
        )
        compiled(
            cute.runtime.from_dlpack(fc1.view(-1), assumed_align=16),
            cute.runtime.from_dlpack(act.view(-1), assumed_align=16),
            cute.runtime.from_dlpack(rot, assumed_align=16),
            Int32(active_m),
            Int32(256),
        )
        torch.cuda.synchronize()

        expected_row0 = (
            torch.nn.functional.silu(gate_row0.float()) * up_row0.float()
        ).to(dtype)
        expected_last = (
            torch.nn.functional.silu(gate_last.float()) * up_last.float()
        ).to(dtype)
        torch.testing.assert_close(
            act[0].float(), expected_row0.float(), atol=3e-2, rtol=2e-2
        )
        torch.testing.assert_close(
            act[-1].float(), expected_last.float(), atol=3e-2, rtol=2e-2
        )
    finally:
        del fc1, act, rot
        torch.cuda.empty_cache()


def test_gemm_packed_weight_and_scale_offsets_exceed_int32_without_wrap(tmp_path: Path):
    """Verify _tile_stream_offsets and packed B/scale/dual_a staging stay 64-bit past 2^31."""
    require_b12x()
    size_n, size_k = 4096, 4096
    gemm = _make_packed_gemm(size_n=size_n, size_k=size_k, num_experts=512)
    harness = _GemmOffsetsAndStageHarness(gemm)

    # 1. Runtime GPU verification of _tile_stream_offsets at expert indices where
    #    b_src_int4 * 4 and scales_expert_off * 4 exceed 2^31 - 1.
    out_i64 = torch.zeros((4,), dtype=torch.int64, device="cuda")
    compiled_off = cute.compile(
        harness.run_offsets,
        cute.runtime.from_dlpack(out_i64, assumed_align=16),
        Int32(1025),
        Int32(3),
        Int32(5),
    )
    for expert_idx, output_n_tile, tile_idx in (
        (1025, 3, 5),
        (8193, 7, 11),
        (32769, 7, 11),
    ):
        compiled_off(
            cute.runtime.from_dlpack(out_i64, assumed_align=16),
            Int32(expert_idx),
            Int32(output_n_tile),
            Int32(tile_idx),
        )
        torch.cuda.synchronize()
        vals = out_i64.tolist()

        b_expert_stride = (size_n * size_k) // (8 * 4)
        s_expert_stride = (size_n * size_k) // (16 * 16)
        b_gl_stride = (16 * size_n) // (8 * 4)
        exp_b_base = expert_idx * b_expert_stride + gemm.b_sh_stride * output_n_tile
        exp_s_off = expert_idx * s_expert_stride
        exp_b_i32 = (exp_b_base + tile_idx * gemm.cta_k_blocks * b_gl_stride) * 4
        exp_s_i32 = (
            exp_s_off
            + gemm.scale_n_groups * (tile_idx * gemm.s_tb_groups)
            + gemm.s_sh_stride * output_n_tile
        ) * 4

        assert vals == [exp_b_base, exp_s_off, exp_b_i32, exp_s_i32]
        assert exp_b_i32 > (1 << 31)
        if expert_idx >= 8193:
            assert exp_s_i32 > (1 << 31)
        if expert_idx == 32769:
            assert exp_s_off > (1 << 31)

    # 2. PTX verification of _stage_k_tile_async (packed B + scales + dual_a):
    #    ensure 64-bit widening multiplies and shifts feed cp.async global source pointers
    #    without signed 32-bit element-to-byte widening.
    a_small = torch.empty((64,), dtype=torch.bfloat16, device="cuda")
    b_small = torch.empty((64,), dtype=torch.int32, device="cuda")
    s_small = torch.empty((64,), dtype=torch.int32, device="cuda")
    ptx = _compile_and_read_ptx(
        tmp_path,
        harness.run_stage_k,
        cute.runtime.from_dlpack(a_small, assumed_align=16),
        cute.runtime.from_dlpack(a_small, assumed_align=16),
        cute.runtime.from_dlpack(b_small, assumed_align=16),
        cute.runtime.from_dlpack(s_small, assumed_align=16),
        Int32(1025),
        Int32(gemm.n_tiles // 2),
        Int32(0),
    )
    assert _WIDE_STRIDE_MUL_RE.search(ptx), (
        "expected 64-bit widening stride multiply in packed staging PTX"
    )
    assert re.search(r"\bshl\.b64\b", ptx), (
        "expected 64-bit byte-offset shift in packed staging PTX"
    )
    assert not _SIGNED_ELEM_WIDEN_RE.search(ptx), (
        "unexpected signed 32-bit element-to-byte widening in packed B/scale/dual_a staging PTX"
    )


def test_gemm_dual_a_stages_row_past_2pow31_bf16_elements():
    """Execute W4A16GemmKernel._stage_a_tile_async on the dual_a alt branch past 2^31 elements."""
    require_b12x()
    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes < _REQUIRE_OVER_4G_VRAM_BYTES:
        pytest.skip(
            f"requires at least 8 GiB free GPU memory, got {free_bytes / (1 << 30):.2f} GiB"
        )

    size_n, size_k = 4096, 4096
    gemm = _make_trellis_dual_a_gemm(size_n=size_n, size_k=size_k, num_experts=16)
    harness = _GemmOffsetsAndStageHarness(gemm)

    # route_index = 524,289 -> element offset 524,289 * 4096 = 2,147,487,744 (> 2^31).
    route_index = 524_289
    num_rows = route_index + 1
    assert route_index * size_k > (1 << 31)

    a_primary = None
    a_alt = None
    try:
        a_primary = torch.zeros((16, size_k), dtype=torch.bfloat16, device="cuda")
        a_alt = torch.zeros((num_rows, size_k), dtype=torch.bfloat16, device="cuda")
        expected_tile = (
            torch.arange(gemm.tile_k, dtype=torch.float32, device="cuda") * 0.25 - 4.0
        ).to(torch.bfloat16)
        a_alt[route_index, : gemm.tile_k].copy_(expected_tile)
        out_u32 = torch.zeros((gemm.tile_k // 2,), dtype=torch.uint32, device="cuda")

        compiled = cute.compile(
            harness.run_stage_a,
            cute.runtime.from_dlpack(a_primary.view(-1), assumed_align=16),
            cute.runtime.from_dlpack(a_alt.view(-1), assumed_align=16),
            cute.runtime.from_dlpack(out_u32, assumed_align=16),
            Int32(route_index),
            Int32(0),
            Int32(gemm.n_tiles // 2),
        )
        compiled(
            cute.runtime.from_dlpack(a_primary.view(-1), assumed_align=16),
            cute.runtime.from_dlpack(a_alt.view(-1), assumed_align=16),
            cute.runtime.from_dlpack(out_u32, assumed_align=16),
            Int32(route_index),
            Int32(0),
            Int32(gemm.n_tiles // 2),
        )
        torch.cuda.synchronize()
        staged_bf16 = out_u32.view(torch.bfloat16)
        assert torch.equal(staged_bf16, expected_tile)
    finally:
        del a_primary, a_alt
        torch.cuda.empty_cache()
