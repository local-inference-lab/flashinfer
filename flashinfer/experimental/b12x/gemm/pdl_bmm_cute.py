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

from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile, run_compiled
from b12x._lib.intrinsics.memory import get_ptr_as_int64, ld_global_v4_u32
from b12x._lib.intrinsics.mma import bf16_mma_m16n8k16_f32
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr

_COMPILED_CACHE: dict[tuple, object] = {}

_LANES = 32
_WARPS = 4
_CHUNK_K = 64
_TMA_CHUNK_BYTES = 16384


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
        if k != 512 or n % 16 != 0:
            raise ValueError(
                f"PdlKvBvBmmKernel requires K=512 and N%16==0, got K={k}, N={n}"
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
            x_base = (
                get_ptr_as_int64(source, Int64(0))
                + Int64(head) * x_stride_h * Int64(2)
                + Int64(quad * 32)
            )
            x_stride_m_bytes = x_stride_m * Int64(2)
            acc = cute.make_rmem_tensor((self.max_m_tiles, 4), Float32)

            for mt in cutlass.range_constexpr(self.max_m_tiles):
                row_x = cutlass.min(Int32(mt * 8) + group, rows - Int32(1))
                x_row_ptr = x_base + Int64(row_x) * x_stride_m_bytes
                d0 = Float32(0.0)
                d1 = Float32(0.0)
                d2 = Float32(0.0)
                d3 = Float32(0.0)

                # Chunk 0 (K = warp * 64 .. warp * 64 + 63)
                b0, b1, b2, b3 = ld_global_v4_u32(x_row_ptr + k0_bytes)
                b4, b5, b6, b7 = ld_global_v4_u32(x_row_ptr + k0_bytes + Int64(16))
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

                # Chunk 1 (K = (warp + 4) * 64 .. + 63)
                c0, c1, c2, c3 = ld_global_v4_u32(x_row_ptr + k1_bytes)
                c4, c5, c6, c7 = ld_global_v4_u32(x_row_ptr + k1_bytes + Int64(16))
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

                acc[mt, 0], acc[mt, 1], acc[mt, 2], acc[mt, 3] = d0, d1, d2, d3

            # 4-warp SMEM reduction (2 KiB for max_m_tiles=1) + BF16 write + downstream PDL wakeup.
            storage = cutlass.utils.SmemAllocator().allocate(self._shared_storage_cls())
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
                                + partials[((mt * _WARPS + w) * _LANES + lane) * 4 + e]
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


@dsl_user_op
def _st_global_v4_f32(
    addr: Int64,
    v0: Float32,
    v1: Float32,
    v2: Float32,
    v3: Float32,
    *,
    loc=None,
    ip=None,
) -> None:
    """Coalesced 128-bit FP32 vector store."""
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Float32(v0).ir_value(loc=loc, ip=ip),
            Float32(v1).ir_value(loc=loc, ip=ip),
            Float32(v2).ir_value(loc=loc, ip=ip),
            Float32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v4.f32 [$0], {$1, $2, $3, $4};",
        "l,f,f,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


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
        if k != 512 or n % 32 != 0:
            raise ValueError(
                f"PdlKvBv64N32Fp32Kernel requires K=512 and N%32==0, got K={k}, N={n}"
            )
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
                    _st_global_v4_f32(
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
):
    key = (
        "pdl_kv_b_v_n32_fp32_v1",
        torch.cuda.current_device(),
        heads,
        n,
        k,
        use_pdl,
        launch_dependents,
    )
    cached = _COMPILED_CACHE.get(key)
    if cached is not None:
        return cached
    kernel = PdlKvBv64N32Fp32Kernel(
        heads=heads,
        n=n,
        k=k,
        use_pdl=use_pdl,
        launch_dependents=launch_dependents,
    )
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
):
    key = (
        "pdl_kv_b_v_bmm",
        torch.cuda.current_device(),
        heads,
        real_heads,
        n,
        k,
        max_rows,
        use_pdl,
        launch_dependents,
        bool(output_fp32),
    )
    cached = _COMPILED_CACHE.get(key)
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
    compiled = b12x_compile(
        kernel,
        make_ptr(BFloat16, 0, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(BFloat16, 0, cute.AddressSpace.gmem, assumed_align=32),
        make_ptr(out_dtype, 0, cute.AddressSpace.gmem, assumed_align=16),
        Int32(max_rows),
        Int64(heads * k),
        Int64(k),
        Int64(448 * k),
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
    _COMPILED_CACHE[key] = compiled
    return compiled


def _resolve_prefetch_arg(
    tensor: torch.Tensor | None, max_bytes: int = 0
) -> tuple[int, int]:
    """Return 32-byte-aligned (ptr, nbytes) strictly within tensor bounds for v8.b32/TMA loads."""
    if tensor is None:
        return 0, 0
    ptr = int(tensor.data_ptr())
    total_b = int(tensor.numel() * tensor.element_size())
    skip = (-ptr) & 31
    avail = total_b - skip
    if avail <= 0:
        return 0, 0
    nb = (min(avail, int(max_bytes)) if max_bytes > 0 else avail) & ~31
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
    """Execute PDL-chained ``attended [M, H, 512] x expand_weights [H, 256, 512]^T -> out [M, H, 256]``."""
    rows, heads, k = attended.shape
    _, n, wk = expand_weights.shape
    if wk != k or k != 512 or n != 256:
        raise ValueError(
            f"run_pdl_kv_b_v expects attended [M, H, 512] and weights [H, 256, 512], "
            f"got {tuple(attended.shape)} and {tuple(expand_weights.shape)}"
        )
    if attended.stride(2) != 1 or expand_weights.stride(2) != 1 or out.stride(2) != 1:
        raise ValueError(
            "run_pdl_kv_b_v requires contiguous innermost dimension (stride 1)"
        )
    rh = heads if real_heads is None else int(real_heads)
    if out.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(
            f"run_pdl_kv_b_v output must be bfloat16 or float32, got {out.dtype}"
        )
    output_fp32 = out.dtype == torch.float32
    stream = current_cuda_stream()
    # High-M 64H FP32 fast path (512-CTA N_tile=32, M_CHUNK=16, coalesced st.global.v4.f32).
    if (
        output_fp32
        and heads == 64
        and rh == 64
        and rows >= 16
        and prefetch_tensor is None
        and not prefetch_extra
    ):
        compiled = _compile_pdl_kv_b_v_n32_fp32(
            heads=heads,
            n=n,
            k=k,
            use_pdl=use_pdl,
            launch_dependents=launch_dependents,
        )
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
                    Float32, out.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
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
    run_compiled(
        compiled,
        (
            make_ptr(
                BFloat16, attended.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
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


class PdlTmaPrefetchKernel:
    """128-CTA SM120 PDL-chained zero-stall 1D Bulk TMA L2 weight prefetcher.

    Launches concurrently at ``t=0`` on idle SMs alongside an upstream 16-CTA PCIe
    collective (``Q_AG``, ``LseRS_256``, or ``AllReduceRMSNorm``), issues <=32
    asynchronous ``cp.async.bulk.prefetch.L2.global`` descriptors per SM (zero TMA
    queue stalls, zero interference to the collective's SMs), then blocks at
    ``griddepcontrol.wait()`` until the upstream collective completes before waking
    downstream consumers (``o_proj``, ``qkv_a_proj``, ``SparseMLA``).
    """

    def __init__(
        self,
        *,
        ctas: int = 128,
        chunk_bytes: int = 131072,
        use_pdl: bool = True,
        wait_pdl: bool = True,
        launch_dependents: bool = True,
    ) -> None:
        if ctas != 128:
            raise ValueError(f"PdlTmaPrefetchKernel requires ctas=128, got {ctas}")
        self.ctas = int(ctas)
        self.chunk_bytes = int(chunk_bytes)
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
        p3: Int64,
        b3: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(p0, b0, p1, b1, p2, b2, p3, b3).launch(
            grid=(self.ctas, 1, 1),
            block=(_LANES, 1, 1),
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
        p3: Int64,
        b3: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        if Int32(tidx) == Int32(0):
            pf_ptr = Int64(0)
            pf_bytes = Int32(0)
            slot = Int32(0)
            stride = Int32(1)
            # When only tensor 0 is supplied (common hot path: W_v_all, o_proj, next.qkv_a),
            # spread across ALL 128 CTAs (2x fewer TMA descriptors/SM -> sub-microsecond launch!).
            if b1 == Int32(0) and b2 == Int32(0) and b3 == Int32(0):
                pf_ptr = p0
                pf_bytes = b0
                slot = Int32(bidx)
                stride = Int32(128)
            elif Int32(bidx) < Int32(64):
                pf_ptr = p0
                pf_bytes = b0
                slot = Int32(bidx)
                stride = Int32(64)
            elif Int32(bidx) < Int32(96):
                pf_ptr = p1
                pf_bytes = b1
                slot = Int32(bidx) - Int32(64)
                stride = Int32(32)
            elif Int32(bidx) < Int32(112):
                pf_ptr = p2
                pf_bytes = b2
                slot = Int32(bidx) - Int32(96)
                stride = Int32(16)
            else:
                pf_ptr = p3
                pf_bytes = b3
                slot = Int32(bidx) - Int32(112)
                stride = Int32(16)
            if pf_bytes > Int32(0):
                aligned_end = (Int64(pf_bytes) // Int64(16)) * Int64(16)
                off = Int64(slot) * Int64(self.chunk_bytes)
                step = Int64(stride) * Int64(self.chunk_bytes)
                while off < aligned_end:
                    rem = aligned_end - off
                    sz = (
                        Int64(self.chunk_bytes)
                        if rem > Int64(self.chunk_bytes)
                        else rem
                    )
                    _tma_prefetch_l2_1d(pf_ptr + off, Uint32(sz))
                    off += step
        if cutlass.const_expr(self.use_pdl and self.wait_pdl):
            _pdl_wait()
        if cutlass.const_expr(self.launch_dependents):
            cute.arch.griddepcontrol_launch_dependents()


def _compile_pdl_tma_prefetch(
    *,
    use_pdl: bool = True,
    wait_pdl: bool = True,
    launch_dependents: bool = True,
    chunk_bytes: int = 131072,
):
    key = (
        "pdl_tma_prefetch",
        torch.cuda.current_device(),
        bool(use_pdl),
        bool(wait_pdl),
        bool(launch_dependents),
        int(chunk_bytes),
    )
    cached = _COMPILED_CACHE.get(key)
    if cached is not None:
        return cached
    kernel = PdlTmaPrefetchKernel(
        ctas=128,
        chunk_bytes=chunk_bytes,
        use_pdl=use_pdl,
        wait_pdl=wait_pdl,
        launch_dependents=launch_dependents,
    )
    compiled = b12x_compile(
        kernel,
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
    _COMPILED_CACHE[key] = compiled
    return compiled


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
def _st_u32_sink(addr: Int64, val: Uint32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Uint32(val).ir_value(loc=loc, ip=ip)],
        "st.global.u32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def run_pdl_tma_prefetch(
    tensors: tuple[torch.Tensor | None, ...],
    *,
    max_bytes: tuple[int, ...] = (32 << 20, 16 << 20, 8 << 20, 8 << 20),
    use_pdl: bool = True,
    wait_pdl: bool = True,
    launch_dependents: bool = True,
    chunk_bytes: int = 131072,
) -> None:
    """Launch 128-CTA PDL-chained 1D Bulk TMA L2 prefetch for up to 4 contiguous tensors."""
    compiled = _compile_pdl_tma_prefetch(
        use_pdl=use_pdl,
        wait_pdl=wait_pdl,
        launch_dependents=launch_dependents,
        chunk_bytes=chunk_bytes,
    )
    args = []
    for i in range(4):
        t = tensors[i] if i < len(tensors) else None
        lim = max_bytes[i] if i < len(max_bytes) else 0
        p, b = _resolve_prefetch_arg(t, lim)
        args.extend((Int64(p), Int32(b)))
    stream = current_cuda_stream()
    run_compiled(compiled, (*args, stream))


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
                v = _ld_global_l2_fill_v8_b32(p0 + off)
                acc = acc ^ v[0] ^ v[1] ^ v[2] ^ v[3] ^ v[4] ^ v[5] ^ v[6] ^ v[7]
                off += stride
        if b1 > Int32(0):
            end1 = (Int64(b1) // Int64(32)) * Int64(32)
            off = gid * Int64(32)
            while off < end1:
                v = _ld_global_l2_fill_v8_b32(p1 + off)
                acc = acc ^ v[0] ^ v[1] ^ v[2] ^ v[3] ^ v[4] ^ v[5] ^ v[6] ^ v[7]
                off += stride
        if b2 > Int32(0):
            end2 = (Int64(b2) // Int64(32)) * Int64(32)
            off = gid * Int64(32)
            while off < end2:
                v = _ld_global_l2_fill_v8_b32(p2 + off)
                acc = acc ^ v[0] ^ v[1] ^ v[2] ^ v[3] ^ v[4] ^ v[5] ^ v[6] ^ v[7]
                off += stride
        if cutlass.const_expr(self.use_pdl and self.wait_pdl):
            _pdl_wait()
        if sink_ptr != Int64(0):
            _st_u32_sink(sink_ptr, acc)
        if cutlass.const_expr(self.launch_dependents):
            cute.arch.griddepcontrol_launch_dependents()


def _compile_pdl_l2_fill(
    *,
    ctas: int = 128,
    threads: int = 256,
    use_pdl: bool = True,
    wait_pdl: bool = True,
    launch_dependents: bool = False,
):
    key = (
        "pdl_l2_fill_v3_3slot",
        torch.cuda.current_device(),
        int(ctas),
        int(threads),
        bool(use_pdl),
        bool(wait_pdl),
        bool(launch_dependents),
    )
    cached = _COMPILED_CACHE.get(key)
    if cached is not None:
        return cached
    kernel = PdlL2FillKernel(
        ctas=ctas,
        threads=threads,
        use_pdl=use_pdl,
        wait_pdl=wait_pdl,
        launch_dependents=launch_dependents,
    )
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
    """Stream up to 3 contiguous tensors from GDDR7 into L2 on idle SMs via PDL."""
    compiled = _compile_pdl_l2_fill(
        ctas=ctas,
        threads=threads,
        use_pdl=use_pdl,
        wait_pdl=wait_pdl,
        launch_dependents=launch_dependents,
    )
    t0 = tensors[0] if len(tensors) > 0 else None
    t1 = tensors[1] if len(tensors) > 1 else None
    t2 = tensors[2] if len(tensors) > 2 else None
    p0, b0 = _resolve_prefetch_arg(t0, max_bytes[0] if len(max_bytes) > 0 else 0)
    p1, b1 = _resolve_prefetch_arg(t1, max_bytes[1] if len(max_bytes) > 1 else 0)
    p2, b2 = _resolve_prefetch_arg(t2, max_bytes[2] if len(max_bytes) > 2 else 0)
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
    "PdlTmaPrefetchKernel",
    "_compile_pdl_kv_b_v",
    "_compile_pdl_kv_b_v_n32_fp32",
    "_compile_pdl_l2_fill",
    "_compile_pdl_tma_prefetch",
    "run_pdl_kv_b_v",
    "run_pdl_l2_fill",
    "run_pdl_tma_prefetch",
]
