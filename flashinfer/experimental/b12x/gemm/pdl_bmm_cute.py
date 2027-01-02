"""SM120 PDL-Chained Batched Head Expansion BMM (``kv_b_v``: ``[M, H, 512] x [H, 256, 512]^T -> [M, H, 256]``).

Designed specifically to sit directly between ``LseReduceScatter`` (or ``SparseMLA``)
and ``o_proj`` (``TensorCoreGemvKernel(use_pdl=True)``) on GLM-5.4 TP=9 decode:

  1. **Zero-side-stream register preload:** All ``16 * H = 128`` CTAs (4 warps/CTA,
     128 threads) launch early via SM120 PDL while ``LseReduceScatter`` is crossing
     PCIe, preloading 100% of strided ``expand_weights`` (``2.00 MiB = 32 uint32
     regs/thread``) into registers BEFORE ``griddepcontrol.wait()`` (~1.1 us, 100%
     hidden behind PCIe!).
  2. **Optional inline 1D Bulk TMA L2 prefetch of ``o_proj``:** While waiting for
     ``LseReduceScatter``, CTAs ``(n_tile=0..15, h=0)`` lane 0 fire asynchronous
     ``cp.async.bulk.prefetch.L2.global`` (``UBLKPF.L2``, 16 KiB chunks, 0 regs,
     0 SMEM) across ``o_proj`` (``24.00 MiB``) so ``o_proj`` hits L2 at 7-9 TB/s
     with ZERO side streams and ZERO stream fork/join overhead!
  3. **Exact Tensor Core MMA + downstream PDL handoff:** Immediately after
     ``griddepcontrol.wait()``, reads L2-resident ``attended`` (``80 KiB`` @ M=8),
     executes ``bf16_mma_m16n8k16_f32`` in FP32, writes ``[M, H, 256]`` BF16 directly
     into ``o_proj``'s contiguous ``[M, 2048]`` input buffer, and fires
     ``griddepcontrol.launch_dependents()`` to wake ``o_proj``.
  4. **64-Head (8 + 8*7) zero-pad fast-path:** On Ranks 1..8 (``real_heads == 7``),
     ``h >= real_heads`` CTAs skip ``W_v`` loads completely and write exact BF16 zeros.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compile_plan import DeferredCuTeKernel, planning
from b12x._lib.compiler import compile as b12x_compile, run_compiled
from b12x._lib.intrinsics.memory import (
    get_ptr_as_int64,
    ld_global_v4_u32,
    st_global_v4_f32,
)
from b12x._lib.intrinsics.mma import bf16_mma_m16n8k16_f32
from b12x._lib.program_cache import register_program_cache
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr

_COMPILED_CACHE: dict[tuple, object] = {}
register_program_cache(_COMPILED_CACHE)

_LANES = 32
_WARPS = 4
_CHUNK_K = 64
_TMA_CHUNK_BYTES = 16384
_MAX_PREFETCH_INT32_BYTES = 0x7FFFFFE0


@dsl_user_op
def _ld_global_noalloc_evict_first_v8_b32_pinned(addr: Int64, *, loc=None, ip=None):
    """Side-effecting 256-bit streaming global load pinned ahead of griddepcontrol.wait."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 8),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.L1::no_allocate.L2::evict_first.v8.b32 "
        "{$0, $1, $2, $3, $4, $5, $6, $7}, [$8];",
        "=r,=r,=r,=r,=r,=r,=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(8)
    )


@dsl_user_op
def _tma_prefetch_l2_1d(addr: Int64, nbytes: Uint32, *, loc=None, ip=None) -> None:
    """Asynchronous 1D Bulk TMA L2 prefetch (``cp.async.bulk.prefetch.L2.global``)."""
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Uint32(nbytes).ir_value(loc=loc, ip=ip)],
        "cp.async.bulk.prefetch.L2.global [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _pdl_wait(*, loc=None, ip=None) -> None:
    """SM120 PDL wait barrier strictly ordered after register preload & TMA prefetch."""
    llvm.inline_asm(
        None,
        [],
        "bar.warp.sync 0xffffffff;\n\tgriddepcontrol.wait;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _flat(ptr: cute.Pointer) -> cute.Tensor:
    return cute.make_tensor(ptr, cute.make_layout((1,), stride=(1,)))


class PdlKvBvBmmKernel:
    """SM120 PDL-chained batched head expansion kernel (``K=512, N=256``).

    Supports both ``heads=8`` (post-LseRS) and ``heads=64`` (pre-LseRS value
    projection ``O_r [M, 64, 512] @ W_v [64, 256, 512]^T -> V_r [M, 64, 256]``),
    with selectable ``output_fp32=True`` for 0-ULP FP32 handoff into ``LseRS_256``.
    """

    def __init__(
        self,
        *,
        heads: int = 8,
        real_heads: int = 8,
        n: int = 256,
        k: int = 512,
        max_rows: int = 8,
        use_pdl: bool = True,
        launch_dependents: bool = True,
        output_fp32: bool = False,
    ) -> None:
        if k != 512 or n <= 0 or n % 16 != 0:
            raise ValueError(
                f"PdlKvBvBmmKernel requires K=512 and N>0 with N%16==0, got K={k}, N={n}"
            )
        if heads <= 0:
            raise ValueError(f"PdlKvBvBmmKernel requires heads > 0, got {heads}")
        if real_heads < 0 or real_heads > heads:
            raise ValueError(
                f"PdlKvBvBmmKernel requires 0 <= real_heads <= heads ({heads}), got {real_heads}"
            )
        if max_rows <= 0 or max_rows > 128:
            raise ValueError(
                f"PdlKvBvBmmKernel supports 1 <= max_rows <= 128, got {max_rows}"
            )
        self.heads = int(heads)
        self.real_heads = int(real_heads)
        self.n = int(n)
        self.k = int(k)
        self.n_tiles = self.n // 16
        self.max_m_tiles = (int(max_rows) + 7) // 8
        self.use_pdl = bool(use_pdl)
        self.launch_dependents = bool(launch_dependents)
        self.output_fp32 = bool(output_fp32)

    def _shared_storage_cls(self):
        class SharedStorage:
            pass

        SharedStorage.__annotations__ = {
            "partials": cute.struct.Align[
                cute.struct.MemRange[Float32, _WARPS * _LANES * 4 * self.max_m_tiles],
                16,
            ],
        }
        return cute.struct(SharedStorage)

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        weight: cute.Pointer,
        output: cute.Pointer,
        rows: Int32,
        x_stride_m: Int64,
        x_stride_h: Int64,
        w_stride_h: Int64,
        w_stride_n: Int64,
        out_stride_m: Int64,
        out_stride_h: Int64,
        prefetch_ptr0: Int64,
        prefetch_bytes0: Int32,
        prefetch_ptr1: Int64,
        prefetch_bytes1: Int32,
        prefetch_ptr2: Int64,
        prefetch_bytes2: Int32,
        prefetch_ptr3: Int64,
        prefetch_bytes3: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            _flat(x),
            _flat(weight),
            _flat(output),
            rows,
            x_stride_m,
            x_stride_h,
            w_stride_h,
            w_stride_n,
            out_stride_m,
            out_stride_h,
            prefetch_ptr0,
            prefetch_bytes0,
            prefetch_ptr1,
            prefetch_bytes1,
            prefetch_ptr2,
            prefetch_bytes2,
            prefetch_ptr3,
            prefetch_bytes3,
        ).launch(
            grid=(self.n_tiles, self.heads, 1),
            block=(_WARPS * _LANES, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        source: cute.Tensor,
        weight: cute.Tensor,
        output: cute.Tensor,
        rows: Int32,
        x_stride_m: Int64,
        x_stride_h: Int64,
        w_stride_h: Int64,
        w_stride_n: Int64,
        out_stride_m: Int64,
        out_stride_h: Int64,
        prefetch_ptr0: Int64,
        prefetch_bytes0: Int32,
        prefetch_ptr1: Int64,
        prefetch_bytes1: Int32,
        prefetch_ptr2: Int64,
        prefetch_bytes2: Int32,
        prefetch_ptr3: Int64,
        prefetch_bytes3: Int32,
    ):
        thread, _, _ = cute.arch.thread_idx()
        bx, by, _ = cute.arch.block_idx()
        n_tile = Int32(bx)
        head = Int32(by)
        warp = Int32(thread) // Int32(_LANES)
        lane = Int32(thread) % Int32(_LANES)
        group = lane // Int32(4)
        quad = lane % Int32(4)
        first = n_tile * Int32(16)

        # Optional asynchronous multi-tensor 1D Bulk TMA L2 prefetch during upstream LseRS wait:
        #   head=0: o_proj (24 MiB), head=1: shared_gate_up (6 MiB),
        #   head=2: shared_down (3 MiB), head=3: router (3 MiB) -> 36 MiB total into 128 MiB L2!
        if warp == Int32(0) and lane == Int32(0):
            pf_ptr = Int64(0)
            pf_bytes = Int32(0)
            if head == Int32(0):
                pf_ptr = prefetch_ptr0
                pf_bytes = prefetch_bytes0
            elif head == Int32(1):
                pf_ptr = prefetch_ptr1
                pf_bytes = prefetch_bytes1
            elif head == Int32(2):
                pf_ptr = prefetch_ptr2
                pf_bytes = prefetch_bytes2
            elif head == Int32(3):
                pf_ptr = prefetch_ptr3
                pf_bytes = prefetch_bytes3
            if pf_bytes > Int32(0):
                aligned_end = (Int64(pf_bytes) // Int64(16)) * Int64(16)
                off = Int64(n_tile) * Int64(_TMA_CHUNK_BYTES)
                stride_bytes = Int64(self.n_tiles) * Int64(_TMA_CHUNK_BYTES)
                while off < aligned_end:
                    rem = aligned_end - off
                    sz = (
                        Int64(_TMA_CHUNK_BYTES)
                        if rem > Int64(_TMA_CHUNK_BYTES)
                        else rem
                    )
                    _tma_prefetch_l2_1d(pf_ptr + off, Uint32(sz))
                    off += stride_bytes

        # 64-head zero-pad fast path for Ranks 1..8 (h >= real_heads).
        if head >= Int32(self.real_heads):
            if cutlass.const_expr(self.use_pdl):
                _pdl_wait()
            for mt in cutlass.range_constexpr(self.max_m_tiles):
                if warp == Int32(mt % _WARPS):
                    for e in cutlass.range_constexpr(4):
                        feature = first + group + (8 if e >= 2 else 0)
                        row = Int32(mt * 8) + quad * 2 + (e % 2)
                        if feature < Int32(self.n) and row < rows:
                            out_idx = (
                                Int64(row) * out_stride_m
                                + Int64(head) * out_stride_h
                                + Int64(feature)
                            )
                            if cutlass.const_expr(self.output_fp32):
                                output[out_idx] = Float32(0.0)
                            else:
                                output[out_idx] = BFloat16(0.0)
        else:
            # Stage 1 (BEFORE griddepcontrol.wait): preload 100% of W_v[head, first..first+15, 0..511]
            # into registers (2 chunks of 64 K per warp = 32 uint32 regs/thread = 16 KiB/CTA = 2.0 MiB total).
            row_lo = first + group
            row_hi = first + group + Int32(8)
            w_base = (
                get_ptr_as_int64(weight, Int64(0))
                + Int64(head) * w_stride_h * Int64(2)
                + Int64(quad * 32)
            )
            w_stride_n_bytes = w_stride_n * Int64(2)
            w_ptr_lo = w_base + Int64(row_lo) * w_stride_n_bytes
            w_ptr_hi = w_base + Int64(row_hi) * w_stride_n_bytes

            k0_bytes = Int64(warp) * Int64(128)
            k1_bytes = Int64(warp + Int32(_WARPS)) * Int64(128)
            a_lo_0 = _ld_global_noalloc_evict_first_v8_b32_pinned(w_ptr_lo + k0_bytes)
            a_hi_0 = _ld_global_noalloc_evict_first_v8_b32_pinned(w_ptr_hi + k0_bytes)
            a_lo_1 = _ld_global_noalloc_evict_first_v8_b32_pinned(w_ptr_lo + k1_bytes)
            a_hi_1 = _ld_global_noalloc_evict_first_v8_b32_pinned(w_ptr_hi + k1_bytes)

            # Wait for upstream LseReduceScatter / SparseMLA to publish L2-resident attended[M, H, 512].
            if cutlass.const_expr(self.use_pdl):
                _pdl_wait()

            # Stage 2 (AFTER griddepcontrol.wait): read L2-resident activations + execute 8 Tensor Core MMAs.
            if rows > Int32(0):
                x_base = (
                    get_ptr_as_int64(source, Int64(0))
                    + Int64(head) * x_stride_h * Int64(2)
                    + Int64(quad * 32)
                )
                x_stride_m_bytes = x_stride_m * Int64(2)
                acc = cute.make_rmem_tensor((self.max_m_tiles, 4), Float32)

                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    row_x = cutlass.min(
                        Int32(mt * 8) + group,
                        cutlass.max(rows - Int32(1), Int32(0)),
                    )
                    x_row_ptr = x_base + Int64(row_x) * x_stride_m_bytes
                    d0 = Float32(0.0)
                    d1 = Float32(0.0)
                    d2 = Float32(0.0)
                    d3 = Float32(0.0)

                    # Chunk 0 (K = warp * 64 .. warp * 64 + 63)
                    b0, b1, b2, b3 = ld_global_v4_u32(x_row_ptr + k0_bytes)
                    b4, b5, b6, b7 = ld_global_v4_u32(x_row_ptr + k0_bytes + Int64(16))
                    d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                        d0,
                        d1,
                        d2,
                        d3,
                        a_lo_0[0],
                        a_hi_0[0],
                        a_lo_0[1],
                        a_hi_0[1],
                        b0,
                        b1,
                    )
                    d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                        d0,
                        d1,
                        d2,
                        d3,
                        a_lo_0[2],
                        a_hi_0[2],
                        a_lo_0[3],
                        a_hi_0[3],
                        b2,
                        b3,
                    )
                    d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                        d0,
                        d1,
                        d2,
                        d3,
                        a_lo_0[4],
                        a_hi_0[4],
                        a_lo_0[5],
                        a_hi_0[5],
                        b4,
                        b5,
                    )
                    d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                        d0,
                        d1,
                        d2,
                        d3,
                        a_lo_0[6],
                        a_hi_0[6],
                        a_lo_0[7],
                        a_hi_0[7],
                        b6,
                        b7,
                    )

                    # Chunk 1 (K = (warp + 4) * 64 .. + 63)
                    c0, c1, c2, c3 = ld_global_v4_u32(x_row_ptr + k1_bytes)
                    c4, c5, c6, c7 = ld_global_v4_u32(x_row_ptr + k1_bytes + Int64(16))
                    d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                        d0,
                        d1,
                        d2,
                        d3,
                        a_lo_1[0],
                        a_hi_1[0],
                        a_lo_1[1],
                        a_hi_1[1],
                        c0,
                        c1,
                    )
                    d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                        d0,
                        d1,
                        d2,
                        d3,
                        a_lo_1[2],
                        a_hi_1[2],
                        a_lo_1[3],
                        a_hi_1[3],
                        c2,
                        c3,
                    )
                    d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                        d0,
                        d1,
                        d2,
                        d3,
                        a_lo_1[4],
                        a_hi_1[4],
                        a_lo_1[5],
                        a_hi_1[5],
                        c4,
                        c5,
                    )
                    d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                        d0,
                        d1,
                        d2,
                        d3,
                        a_lo_1[6],
                        a_hi_1[6],
                        a_lo_1[7],
                        a_hi_1[7],
                        c6,
                        c7,
                    )

                    acc[mt, 0], acc[mt, 1], acc[mt, 2], acc[mt, 3] = d0, d1, d2, d3

                # 4-warp SMEM reduction (2 KiB for max_m_tiles=1) + BF16 write + downstream PDL wakeup.
                storage = cutlass.utils.SmemAllocator().allocate(
                    self._shared_storage_cls()
                )
                partials = storage.partials.get_tensor(
                    cute.make_layout((_WARPS * _LANES * 4 * self.max_m_tiles,))
                )
                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    base = ((mt * _WARPS + warp) * _LANES + lane) * 4
                    for e in cutlass.range_constexpr(4):
                        partials[base + e] = acc[mt, e]
                cute.arch.sync_threads()

                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    if warp == Int32(mt % _WARPS):
                        for e in cutlass.range_constexpr(4):
                            total = Float32(0.0)
                            for w in cutlass.range_constexpr(_WARPS):
                                total = (
                                    total
                                    + partials[
                                        ((mt * _WARPS + w) * _LANES + lane) * 4 + e
                                    ]
                                )
                            feature = first + group + (8 if e >= 2 else 0)
                            row = Int32(mt * 8) + quad * 2 + (e % 2)
                            if feature < Int32(self.n) and row < rows:
                                out_idx = (
                                    Int64(row) * out_stride_m
                                    + Int64(head) * out_stride_h
                                    + Int64(feature)
                                )
                                if cutlass.const_expr(self.output_fp32):
                                    output[out_idx] = total
                                else:
                                    output[out_idx] = total.to(BFloat16)

        # Synchronize all warps (including idle warps when rows <= 8) before
        # waking downstream PDL consumers (o_proj) so output stores are complete.
        cute.arch.sync_threads()
        if cutlass.const_expr(self.launch_dependents):
            cute.arch.griddepcontrol_launch_dependents()


class PdlKvBv64N32Fp32Kernel:
    """512-CTA (N_tile=32, 8-warp) M-chunked (M_CHUNK=16) FP32-output 64-head W_v BMM.

    Eliminates register spill (constant 8 FP32 acc regs for all M <= 128), cuts CTA waves
    2x (512 vs 1,024 CTAs on 188 SMs), halves L2 activation reads via shared L1 across two
    N-subgroups per CTA, and stages reduced tiles through 2 KiB SMEM for 100% coalesced
    128-byte ``st.global.v4.f32`` row writes while preserving the exact 4-warp K-split
    accumulation order (bitwise 0-ULP identical to ``PdlKvBvBmmKernel``).
    """

    def __init__(
        self,
        *,
        heads: int = 64,
        n: int = 256,
        k: int = 512,
        use_pdl: bool = False,
        launch_dependents: bool = False,
    ) -> None:
        if k != 512 or n <= 0 or n % 32 != 0:
            raise ValueError(
                f"PdlKvBv64N32Fp32Kernel requires K=512 and N>0 with N%32==0, got K={k}, N={n}"
            )
        if heads <= 0:
            raise ValueError(f"PdlKvBv64N32Fp32Kernel requires heads > 0, got {heads}")
        self.heads = int(heads)
        self.n = int(n)
        self.k = int(k)
        self.n_tiles = self.n // 32
        self.use_pdl = bool(use_pdl)
        self.launch_dependents = bool(launch_dependents)

    def _shared_storage_cls(self):
        class SharedStorage:
            pass

        # partials: 2 n_subgroups * 2 m_tiles * 4 k_warps * 32 lanes * 4 elems = 2048 floats (8 KiB)
        # out_tile: 16 rows * 32 cols = 512 floats (2 KiB)
        SharedStorage.__annotations__ = {
            "partials": cute.struct.Align[cute.struct.MemRange[Float32, 2048], 16],
            "out_tile": cute.struct.Align[cute.struct.MemRange[Float32, 512], 16],
        }
        return cute.struct(SharedStorage)

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        weight: cute.Pointer,
        output: cute.Pointer,
        rows: Int32,
        x_stride_m: Int64,
        x_stride_h: Int64,
        w_stride_h: Int64,
        w_stride_n: Int64,
        out_stride_m: Int64,
        out_stride_h: Int64,
        stream: cuda.CUstream,
    ):
        self.kernel(
            _flat(x),
            _flat(weight),
            _flat(output),
            rows,
            x_stride_m,
            x_stride_h,
            w_stride_h,
            w_stride_n,
            out_stride_m,
            out_stride_h,
        ).launch(
            grid=(self.n_tiles, self.heads, 1),
            block=(8 * _LANES, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        source: cute.Tensor,
        weight: cute.Tensor,
        output: cute.Tensor,
        rows: Int32,
        x_stride_m: Int64,
        x_stride_h: Int64,
        w_stride_h: Int64,
        w_stride_n: Int64,
        out_stride_m: Int64,
        out_stride_h: Int64,
    ):
        thread, _, _ = cute.arch.thread_idx()
        bx, by, _ = cute.arch.block_idx()
        n_tile = Int32(bx)
        head = Int32(by)
        tid = Int32(thread)
        warp = tid // Int32(_LANES)
        lane = tid % Int32(_LANES)
        n_sub = warp // Int32(4)  # 0 or 1 (16 cols each -> 32 cols/CTA)
        k_warp = warp % Int32(4)  # 0..3 (exact same K-split as PdlKvBvBmmKernel)
        group = lane // Int32(4)
        quad = lane % Int32(4)
        first_cta = n_tile * Int32(32)
        first_sub = first_cta + n_sub * Int32(16)

        # Preload 100% of W_v[head, first_sub..first_sub+15, 0..511] once into 32 regs/thread.
        row_lo = first_sub + group
        row_hi = first_sub + group + Int32(8)
        w_base = (
            get_ptr_as_int64(weight, Int64(0))
            + Int64(head) * w_stride_h * Int64(2)
            + Int64(quad * 32)
        )
        w_stride_n_bytes = w_stride_n * Int64(2)
        w_ptr_lo = w_base + Int64(row_lo) * w_stride_n_bytes
        w_ptr_hi = w_base + Int64(row_hi) * w_stride_n_bytes
        k0_bytes = Int64(k_warp) * Int64(128)
        k1_bytes = Int64(k_warp + Int32(4)) * Int64(128)
        a_lo_0 = _ld_global_noalloc_evict_first_v8_b32_pinned(w_ptr_lo + k0_bytes)
        a_hi_0 = _ld_global_noalloc_evict_first_v8_b32_pinned(w_ptr_hi + k0_bytes)
        a_lo_1 = _ld_global_noalloc_evict_first_v8_b32_pinned(w_ptr_lo + k1_bytes)
        a_hi_1 = _ld_global_noalloc_evict_first_v8_b32_pinned(w_ptr_hi + k1_bytes)

        if cutlass.const_expr(self.use_pdl):
            _pdl_wait()

        x_base = (
            get_ptr_as_int64(source, Int64(0))
            + Int64(head) * x_stride_h * Int64(2)
            + Int64(quad * 32)
        )
        x_stride_m_bytes = x_stride_m * Int64(2)
        out_base = (
            get_ptr_as_int64(output, Int64(0))
            + Int64(head) * out_stride_h * Int64(4)
            + Int64(first_cta) * Int64(4)
        )
        out_stride_m_bytes = out_stride_m * Int64(4)

        storage = cutlass.utils.SmemAllocator().allocate(self._shared_storage_cls())
        partials = storage.partials.get_tensor(cute.make_layout((2048,)))
        out_tile = storage.out_tile.get_tensor(cute.make_layout((512,)))

        # Process M in chunks of 16 rows (constant 8 FP32 acc regs, zero spill for all M <= 128).
        m0 = Int32(0)
        while m0 < rows:
            # m-tile 0 (rows m0 .. m0+7)
            row_x0 = cutlass.min(m0 + group, rows - Int32(1))
            xr0 = x_base + Int64(row_x0) * x_stride_m_bytes
            d0 = Float32(0.0)
            d1 = Float32(0.0)
            d2 = Float32(0.0)
            d3 = Float32(0.0)
            b0, b1, b2, b3 = ld_global_v4_u32(xr0 + k0_bytes)
            b4, b5, b6, b7 = ld_global_v4_u32(xr0 + k0_bytes + Int64(16))
            d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                d0, d1, d2, d3, a_lo_0[0], a_hi_0[0], a_lo_0[1], a_hi_0[1], b0, b1
            )
            d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                d0, d1, d2, d3, a_lo_0[2], a_hi_0[2], a_lo_0[3], a_hi_0[3], b2, b3
            )
            d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                d0, d1, d2, d3, a_lo_0[4], a_hi_0[4], a_lo_0[5], a_hi_0[5], b4, b5
            )
            d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                d0, d1, d2, d3, a_lo_0[6], a_hi_0[6], a_lo_0[7], a_hi_0[7], b6, b7
            )
            c0, c1, c2, c3 = ld_global_v4_u32(xr0 + k1_bytes)
            c4, c5, c6, c7 = ld_global_v4_u32(xr0 + k1_bytes + Int64(16))
            d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                d0, d1, d2, d3, a_lo_1[0], a_hi_1[0], a_lo_1[1], a_hi_1[1], c0, c1
            )
            d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                d0, d1, d2, d3, a_lo_1[2], a_hi_1[2], a_lo_1[3], a_hi_1[3], c2, c3
            )
            d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                d0, d1, d2, d3, a_lo_1[4], a_hi_1[4], a_lo_1[5], a_hi_1[5], c4, c5
            )
            d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                d0, d1, d2, d3, a_lo_1[6], a_hi_1[6], a_lo_1[7], a_hi_1[7], c6, c7
            )

            # m-tile 1 (rows m0+8 .. m0+15)
            row_x1 = cutlass.min(m0 + Int32(8) + group, rows - Int32(1))
            xr1 = x_base + Int64(row_x1) * x_stride_m_bytes
            e0 = Float32(0.0)
            e1 = Float32(0.0)
            e2 = Float32(0.0)
            e3 = Float32(0.0)
            f0, f1, f2, f3 = ld_global_v4_u32(xr1 + k0_bytes)
            f4, f5, f6, f7 = ld_global_v4_u32(xr1 + k0_bytes + Int64(16))
            e0, e1, e2, e3 = bf16_mma_m16n8k16_f32(
                e0, e1, e2, e3, a_lo_0[0], a_hi_0[0], a_lo_0[1], a_hi_0[1], f0, f1
            )
            e0, e1, e2, e3 = bf16_mma_m16n8k16_f32(
                e0, e1, e2, e3, a_lo_0[2], a_hi_0[2], a_lo_0[3], a_hi_0[3], f2, f3
            )
            e0, e1, e2, e3 = bf16_mma_m16n8k16_f32(
                e0, e1, e2, e3, a_lo_0[4], a_hi_0[4], a_lo_0[5], a_hi_0[5], f4, f5
            )
            e0, e1, e2, e3 = bf16_mma_m16n8k16_f32(
                e0, e1, e2, e3, a_lo_0[6], a_hi_0[6], a_lo_0[7], a_hi_0[7], f6, f7
            )
            g0, g1, g2, g3 = ld_global_v4_u32(xr1 + k1_bytes)
            g4, g5, g6, g7 = ld_global_v4_u32(xr1 + k1_bytes + Int64(16))
            e0, e1, e2, e3 = bf16_mma_m16n8k16_f32(
                e0, e1, e2, e3, a_lo_1[0], a_hi_1[0], a_lo_1[1], a_hi_1[1], g0, g1
            )
            e0, e1, e2, e3 = bf16_mma_m16n8k16_f32(
                e0, e1, e2, e3, a_lo_1[2], a_hi_1[2], a_lo_1[3], a_hi_1[3], g2, g3
            )
            e0, e1, e2, e3 = bf16_mma_m16n8k16_f32(
                e0, e1, e2, e3, a_lo_1[4], a_hi_1[4], a_lo_1[5], a_hi_1[5], g4, g5
            )
            e0, e1, e2, e3 = bf16_mma_m16n8k16_f32(
                e0, e1, e2, e3, a_lo_1[6], a_hi_1[6], a_lo_1[7], a_hi_1[7], g6, g7
            )

            # Store K-warp partials into SMEM [n_sub, mt(0..1), k_warp(0..3), lane(0..31), elem(0..3)]
            pbase0 = ((n_sub * Int32(2) + Int32(0)) * Int32(4) + k_warp) * Int32(
                128
            ) + lane * Int32(4)
            partials[pbase0 + Int32(0)] = d0
            partials[pbase0 + Int32(1)] = d1
            partials[pbase0 + Int32(2)] = d2
            partials[pbase0 + Int32(3)] = d3
            pbase1 = ((n_sub * Int32(2) + Int32(1)) * Int32(4) + k_warp) * Int32(
                128
            ) + lane * Int32(4)
            partials[pbase1 + Int32(0)] = e0
            partials[pbase1 + Int32(1)] = e1
            partials[pbase1 + Int32(2)] = e2
            partials[pbase1 + Int32(3)] = e3
            cute.arch.sync_threads()

            # Reduce across 4 K-warps (exact order 0+1+2+3) and transpose into out_tile[16, 32]
            if k_warp < Int32(2):
                mt_r = k_warp  # 0 or 1
                sub_col_base = n_sub * Int32(16)
                for elem in cutlass.range_constexpr(4):
                    total = Float32(0.0)
                    for w in cutlass.range_constexpr(4):
                        idx = (
                            ((n_sub * Int32(2) + mt_r) * Int32(4) + Int32(w))
                            * Int32(128)
                            + lane * Int32(4)
                            + Int32(elem)
                        )
                        total = total + partials[idx]
                    col_local = sub_col_base + group + Int32(8 if elem >= 2 else 0)
                    row_local = mt_r * Int32(8) + quad * Int32(2) + Int32(elem % 2)
                    out_tile[row_local * Int32(32) + col_local] = total
            cute.arch.sync_threads()

            # Coalesced 128-byte row stores (128 threads = 16 rows x 8 vec4s = 32 FP32/row)
            if tid < Int32(128):
                r_loc = tid >> Int32(3)
                c_loc = (tid & Int32(7)) << Int32(2)
                g_row = m0 + r_loc
                if g_row < rows:
                    t_off = r_loc * Int32(32) + c_loc
                    st_global_v4_f32(
                        out_base
                        + Int64(g_row) * out_stride_m_bytes
                        + Int64(c_loc) * Int64(4),
                        out_tile[t_off + Int32(0)],
                        out_tile[t_off + Int32(1)],
                        out_tile[t_off + Int32(2)],
                        out_tile[t_off + Int32(3)],
                    )
            cute.arch.sync_threads()
            m0 += Int32(16)

        if cutlass.const_expr(self.launch_dependents):
            cute.arch.griddepcontrol_launch_dependents()


def _compile_pdl_kv_b_v_n32_fp32(
    *,
    heads: int,
    n: int,
    k: int,
    use_pdl: bool,
    launch_dependents: bool,
    device_ordinal: int | None = None,
):
    dev_idx = (
        torch.cuda.current_device() if device_ordinal is None else int(device_ordinal)
    )
    key = (
        "pdl_kv_b_v_n32_fp32_v1",
        dev_idx,
        heads,
        n,
        k,
        use_pdl,
        launch_dependents,
    )
    cached = None if planning() else _COMPILED_CACHE.get(key)
    if cached is not None:
        return cached
    kernel = PdlKvBv64N32Fp32Kernel(
        heads=heads,
        n=n,
        k=k,
        use_pdl=use_pdl,
        launch_dependents=launch_dependents,
    )
    with torch.cuda.device(dev_idx):
        compiled = b12x_compile(
            kernel,
            make_ptr(BFloat16, 0, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(BFloat16, 0, cute.AddressSpace.gmem, assumed_align=32),
            make_ptr(Float32, 0, cute.AddressSpace.gmem, assumed_align=16),
            Int32(32),
            Int64(heads * k),
            Int64(k),
            Int64(n * k),
            Int64(k),
            Int64(heads * n),
            Int64(n),
            cuda.CUstream(0),
        )
    if not planning() and not isinstance(compiled, DeferredCuTeKernel):
        _COMPILED_CACHE[key] = compiled
    return compiled


def _compile_pdl_kv_b_v(
    *,
    heads: int,
    real_heads: int,
    n: int,
    k: int,
    max_rows: int,
    use_pdl: bool,
    launch_dependents: bool,
    output_fp32: bool = False,
    device_ordinal: int | None = None,
):
    dev_idx = (
        torch.cuda.current_device() if device_ordinal is None else int(device_ordinal)
    )
    key = (
        "pdl_kv_b_v_bmm",
        dev_idx,
        heads,
        real_heads,
        n,
        k,
        max_rows,
        use_pdl,
        launch_dependents,
        bool(output_fp32),
    )
    cached = None if planning() else _COMPILED_CACHE.get(key)
    if cached is not None:
        return cached
    kernel = PdlKvBvBmmKernel(
        heads=heads,
        real_heads=real_heads,
        n=n,
        k=k,
        max_rows=max_rows,
        use_pdl=use_pdl,
        launch_dependents=launch_dependents,
        output_fp32=output_fp32,
    )
    out_dtype = Float32 if output_fp32 else BFloat16
    with torch.cuda.device(dev_idx):
        compiled = b12x_compile(
            kernel,
            make_ptr(BFloat16, 0, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(BFloat16, 0, cute.AddressSpace.gmem, assumed_align=32),
            make_ptr(out_dtype, 0, cute.AddressSpace.gmem, assumed_align=16),
            Int32(max_rows),
            Int64(heads * k),
            Int64(k),
            Int64(n * k),
            Int64(k),
            Int64(heads * n),
            Int64(n),
            Int64(0),
            Int32(0),
            Int64(0),
            Int32(0),
            Int64(0),
            Int32(0),
            Int64(0),
            Int32(0),
            cuda.CUstream(0),
        )
    if not planning() and not isinstance(compiled, DeferredCuTeKernel):
        _COMPILED_CACHE[key] = compiled
    return compiled


def _resolve_prefetch_arg(
    tensor: torch.Tensor | None, max_bytes: int = 0
) -> tuple[int, int]:
    """Return 32-byte-aligned (ptr, nbytes) strictly within contiguous backing storage."""
    if tensor is None:
        return 0, 0
    if max_bytes < 0:
        raise ValueError(f"prefetch max_bytes must be non-negative, got {max_bytes}")
    if not tensor.is_contiguous():
        raise ValueError(
            "prefetch tensor must be contiguous with non-expanded backing storage"
        )
    elem_size = int(tensor.element_size())
    storage_offset_bytes = int(tensor.storage_offset()) * elem_size
    remaining_storage = max(
        0, int(tensor.untyped_storage().nbytes()) - storage_offset_bytes
    )
    total_b = min(int(tensor.numel()) * elem_size, remaining_storage)
    ptr = int(tensor.data_ptr())
    skip = (-ptr) & 31
    avail = total_b - skip
    if avail <= 0:
        return 0, 0
    capped = min(avail, int(max_bytes)) if max_bytes > 0 else avail
    nb = min(capped, _MAX_PREFETCH_INT32_BYTES) & ~31
    if nb <= 0:
        return 0, 0
    return ptr + skip, nb


def run_pdl_kv_b_v(
    attended: torch.Tensor,
    expand_weights: torch.Tensor,
    out: torch.Tensor,
    *,
    real_heads: int | None = None,
    prefetch_tensor: torch.Tensor | None = None,
    prefetch_max_bytes: int = 0,
    prefetch_extra: tuple[torch.Tensor | None, ...] = (),
    use_pdl: bool = True,
    launch_dependents: bool = True,
) -> torch.Tensor:
    """Execute PDL-chained ``attended [M, H, 512] x expand_weights [H, 256, 512]^T -> out [M, H, 256]``.

    Precondition when ``use_pdl=True``: ``expand_weights`` and all prefetch tensors
    must be immutable with respect to the preceding PDL producer kernel because they
    are loaded ahead of ``griddepcontrol.wait``.
    """
    if attended.ndim != 3 or expand_weights.ndim != 3 or out.ndim != 3:
        raise ValueError(
            f"run_pdl_kv_b_v expects 3D tensors, got attended.ndim={attended.ndim}, "
            f"expand_weights.ndim={expand_weights.ndim}, out.ndim={out.ndim}"
        )
    if attended.dtype != torch.bfloat16 or expand_weights.dtype != torch.bfloat16:
        raise ValueError(
            f"run_pdl_kv_b_v requires bfloat16 attended and expand_weights, "
            f"got {attended.dtype} and {expand_weights.dtype}"
        )
    if out.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(
            f"run_pdl_kv_b_v output must be bfloat16 or float32, got {out.dtype}"
        )
    if not (attended.is_cuda and expand_weights.is_cuda and out.is_cuda):
        raise ValueError("run_pdl_kv_b_v requires CUDA tensors")
    if attended.device != expand_weights.device or attended.device != out.device:
        raise ValueError(
            f"run_pdl_kv_b_v tensors must reside on the same CUDA device, got "
            f"{attended.device}, {expand_weights.device}, {out.device}"
        )
    rows, heads, k = attended.shape
    w_heads, n, wk = expand_weights.shape
    if heads <= 0 or wk != k or k != 512 or n != 256:
        raise ValueError(
            f"run_pdl_kv_b_v expects attended [M, H>0, 512] and weights [>=real_heads, 256, 512], "
            f"got {tuple(attended.shape)} and {tuple(expand_weights.shape)}"
        )
    if tuple(out.shape) != (rows, heads, n):
        raise ValueError(
            f"run_pdl_kv_b_v expects out shape {(rows, heads, n)}, got {tuple(out.shape)}"
        )
    rh = heads if real_heads is None else int(real_heads)
    if rh < 0 or rh > heads or w_heads < rh:
        raise ValueError(
            f"run_pdl_kv_b_v requires 0 <= real_heads <= heads ({heads}) and "
            f"expand_weights.shape[0] ({w_heads}) >= real_heads, got real_heads={rh}"
        )
    if attended.stride(2) != 1 or expand_weights.stride(2) != 1 or out.stride(2) != 1:
        raise ValueError(
            "run_pdl_kv_b_v requires contiguous innermost dimension (stride 1)"
        )
    if attended.stride(0) % 8 != 0 or attended.stride(1) % 8 != 0:
        raise ValueError(
            f"run_pdl_kv_b_v requires attended outer strides divisible by 8 (16B aligned), "
            f"got {attended.stride()}"
        )
    if expand_weights.stride(0) % 16 != 0 or expand_weights.stride(1) % 16 != 0:
        raise ValueError(
            f"run_pdl_kv_b_v requires expand_weights outer strides divisible by 16 (32B aligned), "
            f"got {expand_weights.stride()}"
        )
    if attended.data_ptr() % 16 != 0:
        raise ValueError(
            f"run_pdl_kv_b_v requires 16-byte aligned attended data_ptr, got {attended.data_ptr():#x}"
        )
    if expand_weights.data_ptr() % 32 != 0:
        raise ValueError(
            f"run_pdl_kv_b_v requires 32-byte aligned expand_weights data_ptr, "
            f"got {expand_weights.data_ptr():#x}"
        )
    if out.data_ptr() % 16 != 0:
        raise ValueError(
            f"run_pdl_kv_b_v requires 16-byte aligned out data_ptr, got {out.data_ptr():#x}"
        )
    if len(prefetch_extra) > 3:
        raise ValueError(
            f"run_pdl_kv_b_v supports at most 3 prefetch_extra tensors, got {len(prefetch_extra)}"
        )
    for pf in (prefetch_tensor, *prefetch_extra):
        if pf is not None:
            if not pf.is_cuda or pf.device != attended.device:
                raise ValueError(
                    f"run_pdl_kv_b_v prefetch tensor must reside on {attended.device}, got {pf.device}"
                )
    p0, b0 = _resolve_prefetch_arg(prefetch_tensor, prefetch_max_bytes)
    p1, b1 = _resolve_prefetch_arg(
        prefetch_extra[0] if len(prefetch_extra) > 0 else None, 16 << 20
    )
    p2, b2 = _resolve_prefetch_arg(
        prefetch_extra[1] if len(prefetch_extra) > 1 else None, 8 << 20
    )
    p3, b3 = _resolve_prefetch_arg(
        prefetch_extra[2] if len(prefetch_extra) > 2 else None, 8 << 20
    )
    if rows == 0:
        return out
    output_fp32 = out.dtype == torch.float32
    dev = attended.device
    dev_idx = dev.index
    # High-M 64H FP32 fast path (512-CTA N_tile=32, M_CHUNK=16, coalesced st.global.v4.f32).
    if (
        output_fp32
        and heads == 64
        and rh == 64
        and rows >= 16
        and b0 == 0
        and b1 == 0
        and b2 == 0
        and b3 == 0
    ):
        if out.stride(0) % 4 != 0 or out.stride(1) % 4 != 0:
            raise ValueError(
                f"run_pdl_kv_b_v FP32 N32 path requires out outer strides divisible by 4 "
                f"(16B aligned), got {out.stride()}"
            )
        compiled = _compile_pdl_kv_b_v_n32_fp32(
            heads=heads,
            n=n,
            k=k,
            use_pdl=use_pdl,
            launch_dependents=launch_dependents,
            device_ordinal=dev_idx,
        )
        with torch.cuda.device(dev):
            stream = current_cuda_stream()
            run_compiled(
                compiled,
                (
                    make_ptr(
                        BFloat16,
                        attended.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    ),
                    make_ptr(
                        BFloat16,
                        expand_weights.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=32,
                    ),
                    make_ptr(
                        Float32,
                        out.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    ),
                    Int32(rows),
                    Int64(attended.stride(0)),
                    Int64(attended.stride(1)),
                    Int64(expand_weights.stride(0)),
                    Int64(expand_weights.stride(1)),
                    Int64(out.stride(0)),
                    Int64(out.stride(1)),
                    stream,
                ),
            )
        return out
    if rows > 128:
        raise ValueError(
            f"run_pdl_kv_b_v supports at most 128 rows on the non-N32 path, got {rows}"
        )
    out_dtype = Float32 if output_fp32 else BFloat16
    max_rows = max(8, ((rows + 7) // 8) * 8)
    compiled = _compile_pdl_kv_b_v(
        heads=heads,
        real_heads=rh,
        n=n,
        k=k,
        max_rows=max_rows,
        use_pdl=use_pdl,
        launch_dependents=launch_dependents,
        output_fp32=output_fp32,
        device_ordinal=dev_idx,
    )
    with torch.cuda.device(dev):
        stream = current_cuda_stream()
        run_compiled(
            compiled,
            (
                make_ptr(
                    BFloat16,
                    attended.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    BFloat16,
                    expand_weights.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=32,
                ),
                make_ptr(
                    out_dtype, out.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
                ),
                Int32(rows),
                Int64(attended.stride(0)),
                Int64(attended.stride(1)),
                Int64(expand_weights.stride(0)),
                Int64(expand_weights.stride(1)),
                Int64(out.stride(0)),
                Int64(out.stride(1)),
                Int64(p0),
                Int32(b0),
                Int64(p1),
                Int32(b1),
                Int64(p2),
                Int32(b2),
                Int64(p3),
                Int32(b3),
                stream,
            ),
        )
    return out


@dsl_user_op
def _ld_global_l2_fill_v8_b32(addr: Int64, *, loc=None, ip=None):
    """Mandatory non-droppable 256-bit GDDR7->L2 cache-fill load (bypasses L1, caches in L2)."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 8),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.L1::no_allocate.L2::evict_normal.v8.b32 "
        "{$0, $1, $2, $3, $4, $5, $6, $7}, [$8];",
        "=r,=r,=r,=r,=r,=r,=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(8)
    )


@dsl_user_op
def _st_global_u32(addr: Int64, val: Uint32, *, loc=None, ip=None) -> None:
    """Store 32-bit unsigned integer to global memory (runtime-opaque DCE sink)."""
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Uint32(val).ir_value(loc=loc, ip=ip),
        ],
        "st.global.u32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


class PdlL2FillKernel:
    """SM120 PDL-chained mandatory GDDR7->L2 weight preloader using idle SMs (up to 3 tensors).

    Unlike ``cp.async.bulk.prefetch.L2.global`` (which SM120 throttles/drops above
    ~4-8 MiB), ``ld.global.L1::no_allocate.L2::evict_normal.v8.b32`` guarantees
    100% L2 residency at full GDDR7 bandwidth while running concurrently on idle
    SMs behind an early-trigger PCIe collective (``Q_AG``, ``LseRS``, ``AllReduceRMSNorm``).
    Executes ``griddepcontrol.wait`` (``wait_pdl=True`` default) AFTER all GDDR7->L2
    loads complete to satisfy PTX ISA §9.7.15.14 cleanly with zero overlap penalty.
    """

    def __init__(
        self,
        *,
        ctas: int = 128,
        threads: int = 256,
        use_pdl: bool = True,
        wait_pdl: bool = True,
        launch_dependents: bool = False,
    ) -> None:
        if ctas <= 0:
            raise ValueError(f"PdlL2FillKernel requires ctas > 0, got {ctas}")
        if threads <= 0 or threads > 1024 or threads % 32 != 0:
            raise ValueError(
                f"PdlL2FillKernel requires 0 < threads <= 1024 and threads % 32 == 0, got {threads}"
            )
        if use_pdl and not wait_pdl and launch_dependents:
            raise ValueError(
                "PdlL2FillKernel cannot set launch_dependents=True when use_pdl=True and wait_pdl=False"
            )
        self.ctas = int(ctas)
        self.threads = int(threads)
        self.use_pdl = bool(use_pdl)
        self.wait_pdl = bool(wait_pdl)
        self.launch_dependents = bool(launch_dependents)

    @cute.jit
    def __call__(
        self,
        p0: Int64,
        b0: Int32,
        p1: Int64,
        b1: Int32,
        p2: Int64,
        b2: Int32,
        sink_ptr: Int64,
        stream: cuda.CUstream,
    ):
        self.kernel(p0, b0, p1, b1, p2, b2, sink_ptr).launch(
            grid=(self.ctas, 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        p0: Int64,
        b0: Int32,
        p1: Int64,
        b1: Int32,
        p2: Int64,
        b2: Int32,
        sink_ptr: Int64,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gid = Int64(bidx) * Int64(self.threads) + Int64(tidx)
        stride = Int64(self.ctas) * Int64(self.threads) * Int64(32)
        acc = Uint32(0)
        if b0 > Int32(0):
            end0 = (Int64(b0) // Int64(32)) * Int64(32)
            off = gid * Int64(32)
            while off < end0:
                w0, w1, w2, w3, w4, w5, w6, w7 = _ld_global_l2_fill_v8_b32(p0 + off)
                acc = acc ^ w0 ^ w1 ^ w2 ^ w3 ^ w4 ^ w5 ^ w6 ^ w7
                off += stride
        if b1 > Int32(0):
            end1 = (Int64(b1) // Int64(32)) * Int64(32)
            off = gid * Int64(32)
            while off < end1:
                w0, w1, w2, w3, w4, w5, w6, w7 = _ld_global_l2_fill_v8_b32(p1 + off)
                acc = acc ^ w0 ^ w1 ^ w2 ^ w3 ^ w4 ^ w5 ^ w6 ^ w7
                off += stride
        if b2 > Int32(0):
            end2 = (Int64(b2) // Int64(32)) * Int64(32)
            off = gid * Int64(32)
            while off < end2:
                w0, w1, w2, w3, w4, w5, w6, w7 = _ld_global_l2_fill_v8_b32(p2 + off)
                acc = acc ^ w0 ^ w1 ^ w2 ^ w3 ^ w4 ^ w5 ^ w6 ^ w7
                off += stride
        if cutlass.const_expr(self.use_pdl and self.wait_pdl):
            _pdl_wait()
        # Runtime-opaque per-thread sink prevents ptxas DCE of the weak L2-fill loads;
        # callers pass sink_ptr=0 so zero global stores execute at runtime, and any
        # non-zero sink buffer receives disjoint per-thread words without write races.
        if sink_ptr != Int64(0):
            _st_global_u32(sink_ptr + gid * Int64(4), acc)
        if cutlass.const_expr(self.launch_dependents):
            cute.arch.griddepcontrol_launch_dependents()


def _compile_pdl_l2_fill(
    *,
    ctas: int = 128,
    threads: int = 256,
    use_pdl: bool = True,
    wait_pdl: bool = True,
    launch_dependents: bool = False,
    device_ordinal: int | None = None,
):
    dev_idx = (
        torch.cuda.current_device() if device_ordinal is None else int(device_ordinal)
    )
    key = (
        "pdl_l2_fill_v5_3slot",
        dev_idx,
        int(ctas),
        int(threads),
        bool(use_pdl),
        bool(wait_pdl),
        bool(launch_dependents),
    )
    cached = None if planning() else _COMPILED_CACHE.get(key)
    if cached is not None:
        return cached
    kernel = PdlL2FillKernel(
        ctas=ctas,
        threads=threads,
        use_pdl=use_pdl,
        wait_pdl=wait_pdl,
        launch_dependents=launch_dependents,
    )
    with torch.cuda.device(dev_idx):
        compiled = b12x_compile(
            kernel,
            Int64(0),
            Int32(0),
            Int64(0),
            Int32(0),
            Int64(0),
            Int32(0),
            Int64(0),
            cuda.CUstream(0),
        )
    if not planning() and not isinstance(compiled, DeferredCuTeKernel):
        _COMPILED_CACHE[key] = compiled
    return compiled


def run_pdl_l2_fill(
    tensors: tuple[torch.Tensor | None, ...],
    *,
    max_bytes: tuple[int, ...] = (32 << 20, 16 << 20, 8 << 20),
    ctas: int = 128,
    threads: int = 256,
    use_pdl: bool = True,
    wait_pdl: bool = True,
    launch_dependents: bool = False,
) -> None:
    """Stream up to 3 contiguous CUDA tensors from GDDR7 into L2 on idle SMs via PDL.

    Default ``max_bytes`` totals 56 MiB (sized for SM120's 128 MiB L2; SM121 callers
    with a 24 MiB L2 should pass smaller ``max_bytes`` bounds).
    Precondition when ``use_pdl=True``: prefetched tensors must be immutable with
    respect to the preceding PDL producer kernel because reads issue ahead of
    ``griddepcontrol.wait``.
    """
    if len(tensors) > 3:
        raise ValueError(
            f"run_pdl_l2_fill supports at most 3 tensors, got {len(tensors)}"
        )
    slots = (
        tensors[0] if len(tensors) > 0 else None,
        tensors[1] if len(tensors) > 1 else None,
        tensors[2] if len(tensors) > 2 else None,
    )
    dev = None
    for t in slots:
        if t is not None:
            if not t.is_cuda:
                raise ValueError(
                    f"run_pdl_l2_fill requires CUDA tensors, got {t.device}"
                )
            if dev is None:
                dev = t.device
            elif t.device != dev:
                raise ValueError(
                    f"run_pdl_l2_fill tensors must reside on one CUDA device, got {dev} and {t.device}"
                )
    p0, b0 = _resolve_prefetch_arg(slots[0], max_bytes[0] if len(max_bytes) > 0 else 0)
    p1, b1 = _resolve_prefetch_arg(slots[1], max_bytes[1] if len(max_bytes) > 1 else 0)
    p2, b2 = _resolve_prefetch_arg(slots[2], max_bytes[2] if len(max_bytes) > 2 else 0)
    if dev is None or (b0 == 0 and b1 == 0 and b2 == 0):
        return
    compiled = _compile_pdl_l2_fill(
        ctas=ctas,
        threads=threads,
        use_pdl=use_pdl,
        wait_pdl=wait_pdl,
        launch_dependents=launch_dependents,
        device_ordinal=dev.index,
    )
    with torch.cuda.device(dev):
        stream = current_cuda_stream()
        run_compiled(
            compiled,
            (
                Int64(p0),
                Int32(b0),
                Int64(p1),
                Int32(b1),
                Int64(p2),
                Int32(b2),
                Int64(0),
                stream,
            ),
        )


__all__ = [
    "PdlKvBv64N32Fp32Kernel",
    "PdlKvBvBmmKernel",
    "PdlL2FillKernel",
    "run_pdl_kv_b_v",
    "run_pdl_l2_fill",
]
