"""Single-launch SM120 fused BF16 Router GEMV + Top-K with PDL weight prefetch.

For decode/verify/draft batches (``M <= 32``, ``H % 64 == 0``, ``1 <= E <= 1024``,
``1 <= K <= 32``), fuses the router linear projection ``x @ weight.T`` and
DeepSeek-V4.1 Top-K selection (``sigmoid`` / ``softmax`` / ``sqrtsoftplus``,
optional ``correction_bias``, ``image_correction_bias`` + ``image_mask``,
``num_valid_tokens``, renormalization, and ``routed_scaling_factor``) into a
single CUDA-graph-safe CuTe DSL launch:

1. Launches with SM120 PDL (``use_pdl=True``) and prefetches up to 2 K-chunks
   per warp of the immutable BF16 router weights directly into registers via
   streaming ``ld.global.nc`` BEFORE calling ``griddepcontrol_wait()``. For
   DeepSeek-V4.1 (``H=5120, E=384, split_k=5`` -> 120 CTAs, 8 warps,
   ``chunks_per_warp=2``), **100% of the 3.93 MB router weight matrix**
   prefetches into registers over idle GDDR7 during the preceding PCIe
   ``ClusterMhcAllReducePostYNorm`` spin-wait.
2. After ``griddepcontrol_wait()``, reads the freshly produced L2-resident
   activations via coherent ``ld.global.v4.u32``, executes BF16 ``m16n8k16``
   Tensor Core MMAs, writes split-K FP32 partials into caller-owned scratch,
   and performs a deadlock-free GPU-scope release-acquire atomic arrival on a
   caller-owned ``arrive_counter`` (reset to 0 by the last CTA for CUDA-graph
   replay safety).
3. The single last-arriving CTA reduces partials across all warps in parallel
   (1 warp per token for ``M <= 8``), writes ``router_logits``,
   computes bit-exact IEEE-754 descending-ID tie-broken Top-K (matching
   ``b12x.moe._shared.routing.route_topk``), and emits
   ``griddepcontrol_launch_dependents()`` directly into downstream MoE kernels.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile, run_compiled
from b12x._lib.intrinsics.math import div_rn_f32, fabs_f32, fmax_f32
from b12x._lib.intrinsics.memory import (
    get_ptr_as_int64,
    ld_global_cg_f32,
    ld_global_nc_v4_u32,
    ld_global_v4_u32,
    u32_as_f32,
)
from b12x._lib.intrinsics.mma import bf16_mma_m16n8k16_f32
from b12x._lib.intrinsics.packed import f32_to_raw_bits
from b12x._lib.program_cache import program_cache
from b12x._lib.utils.device import (
    cuda_stream_from_int_or_current,
    cuda_stream_to_int,
    current_cuda_stream,
    get_active_sm_count,
)
from b12x._lib.utils.pointers import make_ptr

FUSED_ROUTER_TOPK_MAX_ROWS = 32
FUSED_ROUTER_TOPK_MAX_EXPERTS = 1024
FUSED_ROUTER_TOPK_MAX_K = 32
_CHUNK_K = 64
_LANES = 32
_MAX_WARPS = 8


@dsl_user_op
def _ld_global_nc_prefetch_v4_u32(addr: Int64, *, loc=None, ip=None):
    """Side-effecting 128-bit streaming global load pinned ahead of griddepcontrol.wait."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.L1::no_allocate.L2::256B.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [2], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _prefetch_global_l2(addr: Int64, *, loc=None, ip=None) -> None:
    """Prefetch cache line into L2 ahead of griddepcontrol.wait."""
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "prefetch.global.L2 [$0];",
        "l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_global_nc_v4_f32(addr: Int64, *, loc=None, ip=None):
    """Coalesced 128-bit read-only FP32 load (for correction_bias / image_bias)."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [2], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _ld_global_cg_v4_f32(addr: Int64, *, loc=None, ip=None):
    """Coalesced 128-bit L2-coherent FP32 load."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.cg.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [2], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _pdl_wait(*, loc=None, ip=None) -> None:
    """SM120 PDL wait barrier pinned strictly after prefetched weight loads."""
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


@dsl_user_op
def _fence_acq_rel_gpu(*, loc=None, ip=None) -> None:
    """GPU-scope release-acquire memory fence ordering cross-CTA global stores/loads."""
    llvm.inline_asm(
        None,
        [],
        "fence.acq_rel.gpu;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _atomic_add_acq_rel_gpu_i32(addr: Int64, val: Int32, *, loc=None, ip=None) -> Int32:
    """GPU-scope release-acquire int32 atomic add; returns previous value."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [
                Int64(addr).ir_value(loc=loc, ip=ip),
                Int32(val).ir_value(loc=loc, ip=ip),
            ],
            "atom.acq_rel.gpu.global.add.s32 $0, [$1], $2;",
            "=r,l,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_relaxed_gpu_i32(addr: Int64, val: Int32, *, loc=None, ip=None) -> None:
    """GPU-scope relaxed int32 store (last CTA resets arrive_counter to 0)."""
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Int32(val).ir_value(loc=loc, ip=ip),
        ],
        "st.relaxed.gpu.global.s32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _max_u64(a: Uint64, b: Uint64, *, loc=None, ip=None) -> Uint64:
    return Uint64(
        llvm.inline_asm(
            T.i64(),
            [
                Uint64(a).ir_value(loc=loc, ip=ip),
                Uint64(b).ir_value(loc=loc, ip=ip),
            ],
            "max.u64 $0, $1, $2;",
            "=l,l,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _warp_reduce_max_u64(val: Uint64, *, loc=None, ip=None) -> Uint64:
    """Full 32-lane warp max over unsigned 64-bit packed (key_u32 << 16 | id)."""
    return Uint64(
        llvm.inline_asm(
            T.i64(),
            [Uint64(val).ir_value(loc=loc, ip=ip)],
            """{
                .reg .u64 acc, peer;
                .reg .u32 lo, hi, plo, phi;
                mov.u64 acc, $1;
                mov.b64 {lo, hi}, acc;
                shfl.sync.bfly.b32 plo, lo, 16, 0x1f, 0xffffffff;
                shfl.sync.bfly.b32 phi, hi, 16, 0x1f, 0xffffffff;
                mov.b64 peer, {plo, phi};
                max.u64 acc, acc, peer;
                mov.b64 {lo, hi}, acc;
                shfl.sync.bfly.b32 plo, lo, 8, 0x1f, 0xffffffff;
                shfl.sync.bfly.b32 phi, hi, 8, 0x1f, 0xffffffff;
                mov.b64 peer, {plo, phi};
                max.u64 acc, acc, peer;
                mov.b64 {lo, hi}, acc;
                shfl.sync.bfly.b32 plo, lo, 4, 0x1f, 0xffffffff;
                shfl.sync.bfly.b32 phi, hi, 4, 0x1f, 0xffffffff;
                mov.b64 peer, {plo, phi};
                max.u64 acc, acc, peer;
                mov.b64 {lo, hi}, acc;
                shfl.sync.bfly.b32 plo, lo, 2, 0x1f, 0xffffffff;
                shfl.sync.bfly.b32 phi, hi, 2, 0x1f, 0xffffffff;
                mov.b64 peer, {plo, phi};
                max.u64 acc, acc, peer;
                mov.b64 {lo, hi}, acc;
                shfl.sync.bfly.b32 plo, lo, 1, 0x1f, 0xffffffff;
                shfl.sync.bfly.b32 phi, hi, 1, 0x1f, 0xffffffff;
                mov.b64 peer, {plo, phi};
                max.u64 $0, acc, peer;
            }""",
            "=l,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _pack_u64_key_id(key_u32: Uint32, expert_id: Int32, *, loc=None, ip=None) -> Uint64:
    """Pack ``(uint64(key_u32) << 16) | uint64(expert_id & 0xFFFF)``."""
    return Uint64(
        llvm.inline_asm(
            T.i64(),
            [
                Uint32(key_u32).ir_value(loc=loc, ip=ip),
                Int32(expert_id).ir_value(loc=loc, ip=ip),
            ],
            """{
                .reg .u64 hi, lo;
                cvt.u64.u32 hi, $1;
                shl.b64 hi, hi, 16;
                cvt.u64.u32 lo, $2;
                and.b64 lo, lo, 0xffff;
                or.b64 $0, hi, lo;
            }""",
            "=l,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _warp_reduce_sum_f32(val: Float32) -> Float32:
    val = val + cute.arch.shuffle_sync_bfly(val, offset=16)
    val = val + cute.arch.shuffle_sync_bfly(val, offset=8)
    val = val + cute.arch.shuffle_sync_bfly(val, offset=4)
    val = val + cute.arch.shuffle_sync_bfly(val, offset=2)
    val = val + cute.arch.shuffle_sync_bfly(val, offset=1)
    return val


@cute.jit
def _warp_reduce_max_f32(val: Float32) -> Float32:
    val = fmax_f32(val, cute.arch.shuffle_sync_bfly(val, offset=16))
    val = fmax_f32(val, cute.arch.shuffle_sync_bfly(val, offset=8))
    val = fmax_f32(val, cute.arch.shuffle_sync_bfly(val, offset=4))
    val = fmax_f32(val, cute.arch.shuffle_sync_bfly(val, offset=2))
    val = fmax_f32(val, cute.arch.shuffle_sync_bfly(val, offset=1))
    return val


@cute.jit
def _flat(pointer: cute.Pointer):
    return cute.make_tensor(pointer, cute.make_layout((Int64(1) << Int64(40),)))


def fused_router_topk_split_k(hidden: int, experts: int, sm_count: int) -> int:
    """Select split-K maximizing SM occupancy while keeping full single-wave co-residency.

    Reserves 16 SMs on >=128-SM GPUs so ``FusedRouterTopKKernel`` co-resides 100%
    simultaneously with ``ClusterMhcAllReducePostYNorm`` (4..16 CTAs) during PDL
    weight prefetch. For ``H=5120, E=384`` on 188-SM SM120, selects ``split_k=5``
    (``24 * 5 = 120`` CTAs, ``chunks_per_warp=2`` -> 100% of the 3.93 MB router
    weight matrix prefetched into registers before ``griddepcontrol_wait()``).
    """
    hidden = int(hidden)
    experts = int(experts)
    sm_count = int(sm_count)
    total_chunks = hidden // _CHUNK_K
    n_blocks = (experts + 15) // 16
    sm_budget = (
        max(n_blocks, sm_count - 16) if sm_count >= 128 else max(n_blocks, sm_count - 8)
    )
    max_split = max(1, sm_budget // n_blocks)
    best = 1
    for sk in range(min(max_split, total_chunks), 0, -1):
        if total_chunks % sk == 0:
            chunks_per_split = total_chunks // sk
            # Prefer warps=8 (chunks_per_split divisible by 8) for full CTA width
            # and parallel 8-warp Top-K finalization.
            if chunks_per_split >= _MAX_WARPS and chunks_per_split % _MAX_WARPS == 0:
                best = sk
                break
    return best


def fused_router_topk_partials_shape(
    max_rows: int, experts: int, split_k: int
) -> tuple[int, int, int, int]:
    """Return caller-owned FP32 partials shape ``(ceil(E/16), split_k, max_rows, 16)``."""
    return ((int(experts) + 15) // 16, int(split_k), int(max_rows), 16)


def fused_router_topk_counter_shape(experts: int) -> tuple[int]:
    """Return caller-owned zero-initialized int32 counter shape ``(ceil(E/16) + 1,)``."""
    return ((int(experts) + 15) // 16 + 1,)


def supports_fused_router_topk(
    device: torch.device,
    max_rows: int,
    hidden: int,
    experts: int,
    top_k: int,
) -> bool:
    """Return True when SM120 single-launch fused Router GEMV + Top-K is supported."""
    if device.type != "cuda":
        return False
    major, _ = torch.cuda.get_device_capability(device)
    if major < 12:
        return False
    return (
        1 <= int(max_rows) <= FUSED_ROUTER_TOPK_MAX_ROWS
        and int(hidden) >= _CHUNK_K
        and int(hidden) % _CHUNK_K == 0
        and 1 <= int(experts) <= FUSED_ROUTER_TOPK_MAX_EXPERTS
        and 1 <= int(top_k) <= min(FUSED_ROUTER_TOPK_MAX_K, int(experts))
    )


class FusedRouterTopKKernel:
    """SM120 single-launch BF16 TC Router GEMV + DS4.1 Top-K with PDL weight prefetch."""

    def __init__(
        self,
        hidden: int,
        experts: int,
        top_k: int,
        max_rows: int = 16,
        split_k: int = 5,
        *,
        score_func: str = "sigmoid",
        renormalize: bool = True,
        has_correction_bias: bool = True,
        has_image_bias: bool = False,
        has_valid_tokens: bool = False,
        bias_is_bf16: bool = False,
        use_pdl: bool = True,
    ):
        self.hidden = int(hidden)
        self.experts = int(experts)
        self.top_k = int(top_k)
        self.max_rows = int(max_rows)
        self.split_k = int(split_k)
        if self.hidden <= 0 or self.hidden % _CHUNK_K != 0:
            raise ValueError(
                f"hidden must be a positive multiple of {_CHUNK_K}, got {hidden}"
            )
        if not 1 <= self.experts <= FUSED_ROUTER_TOPK_MAX_EXPERTS:
            raise ValueError(
                f"experts must be in [1, {FUSED_ROUTER_TOPK_MAX_EXPERTS}], got {experts}"
            )
        if not 1 <= self.top_k <= min(FUSED_ROUTER_TOPK_MAX_K, self.experts):
            raise ValueError(
                f"top_k must be in [1, {min(FUSED_ROUTER_TOPK_MAX_K, self.experts)}], got {top_k}"
            )
        if not 1 <= self.max_rows <= FUSED_ROUTER_TOPK_MAX_ROWS:
            raise ValueError(
                f"max_rows must be in [1, {FUSED_ROUTER_TOPK_MAX_ROWS}], got {max_rows}"
            )
        if score_func not in ("sigmoid", "softmax", "sqrtsoftplus"):
            raise ValueError(f"unsupported score_func: {score_func!r}")
        total_chunks = self.hidden // _CHUNK_K
        if self.split_k < 1 or total_chunks % self.split_k != 0:
            raise ValueError(
                f"split_k={self.split_k} must divide hidden//64={total_chunks}"
            )
        self.chunks_per_split = total_chunks // self.split_k
        self.warps = min(_MAX_WARPS, self.chunks_per_split)
        while self.chunks_per_split % self.warps != 0:
            self.warps -= 1
        self.chunks_per_warp = self.chunks_per_split // self.warps
        self.prefetch_chunks = min(2, self.chunks_per_warp)
        self.n_blocks = (self.experts + 15) // 16
        self.total_ctas = self.n_blocks * self.split_k
        self.max_m_tiles = (self.max_rows + 7) // 8
        self.experts_per_lane = (self.experts + 31) // 32
        self.score_func = str(score_func)
        self.renormalize = bool(renormalize)
        self.has_correction_bias = bool(has_correction_bias)
        self.has_image_bias = bool(has_image_bias)
        self.has_valid_tokens = bool(has_valid_tokens)
        self.bias_is_bf16 = bool(bias_is_bf16)
        self.use_pdl = bool(use_pdl)

    def _shared_storage_cls(self):
        class SharedStorage:
            pass

        SharedStorage.__annotations__ = {
            "partials": cute.struct.Align[
                cute.struct.MemRange[
                    Float32, self.warps * _LANES * 4 * self.max_m_tiles
                ],
                16,
            ],
            "is_last": cute.struct.Align[cute.struct.MemRange[Int32, 1], 4],
        }
        return cute.struct(SharedStorage)

    @cute.jit
    def __call__(
        self,
        x_ptr: cute.Pointer,
        weight_ptr: cute.Pointer,
        partials_ptr: cute.Pointer,
        counter_ptr: cute.Pointer,
        router_logits_ptr: cute.Pointer,
        topk_logits_ptr: cute.Pointer,
        topk_ids_ptr: cute.Pointer,
        topk_weights_ptr: cute.Pointer,
        correction_bias_ptr: cute.Pointer,
        image_bias_ptr: cute.Pointer,
        image_mask_ptr: cute.Pointer,
        num_valid_tokens_ptr: cute.Pointer,
        routed_scaling_factor: Float32,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            x_ptr,
            weight_ptr,
            partials_ptr,
            _flat(partials_ptr),
            counter_ptr,
            router_logits_ptr,
            _flat(router_logits_ptr),
            _flat(topk_logits_ptr),
            _flat(topk_ids_ptr),
            _flat(topk_weights_ptr),
            correction_bias_ptr,
            _flat(correction_bias_ptr),
            image_bias_ptr,
            _flat(image_bias_ptr),
            _flat(image_mask_ptr),
            _flat(num_valid_tokens_ptr),
            routed_scaling_factor,
            rows,
        ).launch(
            grid=(self.n_blocks, self.split_k, 1),
            block=(self.warps * _LANES, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def _mma_chunk_64(
        self,
        acc: cute.Tensor,
        wa,
        wb,
        x_base: Int64,
        offset: Int64,
        group: Int32,
        rows: Int32,
    ):
        x_row_bytes = Int64(self.hidden * 2)
        for mt in cutlass.range_constexpr(self.max_m_tiles):
            if Int32(mt * 8) < rows:
                token = cutlass.min(Int32(mt * 8) + group, rows - Int32(1))
                px = x_base + Int64(token) * x_row_bytes + offset
                if cutlass.const_expr(self.use_pdl):
                    x0, x1, x2, x3 = ld_global_v4_u32(px)
                    x4, x5, x6, x7 = ld_global_v4_u32(px + Int64(16))
                else:
                    x0, x1, x2, x3 = ld_global_nc_v4_u32(px)
                    x4, x5, x6, x7 = ld_global_nc_v4_u32(px + Int64(16))
                xs = (x0, x1, x2, x3, x4, x5, x6, x7)
                a0, a1, a2, a3 = acc[mt, 0], acc[mt, 1], acc[mt, 2], acc[mt, 3]
                for s in cutlass.range_constexpr(4):
                    a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                        a0,
                        a1,
                        a2,
                        a3,
                        wa[2 * s],
                        wb[2 * s],
                        wa[2 * s + 1],
                        wb[2 * s + 1],
                        xs[2 * s],
                        xs[2 * s + 1],
                    )
                acc[mt, 0], acc[mt, 1], acc[mt, 2], acc[mt, 3] = a0, a1, a2, a3

    @cute.kernel
    def kernel(
        self,
        x_ptr: cute.Pointer,
        weight_ptr: cute.Pointer,
        partials_ptr: cute.Pointer,
        partials_gmem: cute.Tensor,
        counter_ptr: cute.Pointer,
        router_logits_ptr: cute.Pointer,
        router_logits: cute.Tensor,
        topk_logits: cute.Tensor,
        topk_ids: cute.Tensor,
        topk_weights: cute.Tensor,
        correction_bias_ptr: cute.Pointer,
        correction_bias: cute.Tensor,
        image_bias_ptr: cute.Pointer,
        image_bias: cute.Tensor,
        image_mask: cute.Tensor,
        num_valid_tokens: cute.Tensor,
        routed_scaling_factor: Float32,
        rows: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        n_tile, k_split, _ = cute.arch.block_idx()
        tid = Int32(tid)
        warp = tid // Int32(_LANES)
        lane = tid % Int32(_LANES)
        group = lane >> Int32(2)
        quad = lane & Int32(3)

        first_e = Int32(n_tile) * Int32(16)
        row_a = cutlass.min(first_e + group, Int32(self.experts - 1))
        row_b = cutlass.min(first_e + group + Int32(8), Int32(self.experts - 1))
        weight_base = Int64(weight_ptr.toint())
        x_base = Int64(x_ptr.toint())
        w_row_bytes = Int64(self.hidden * 2)
        split_chunk_base = Int32(k_split) * Int32(self.chunks_per_split)

        # Stage 1 (PDL overlap prologue): prefetch immutable BF16 router weights directly
        # into registers over idle GDDR7 while preceding ClusterMhcAllReducePostYNorm runs.
        chunk0 = split_chunk_base + warp * Int32(self.chunks_per_warp)
        off0 = Int64(chunk0) * Int64(128) + Int64(quad * 32)
        pa0 = weight_base + Int64(row_a) * w_row_bytes + off0
        pb0 = weight_base + Int64(row_b) * w_row_bytes + off0
        w0a0, w0a1, w0a2, w0a3 = _ld_global_nc_prefetch_v4_u32(pa0)
        w0a4, w0a5, w0a6, w0a7 = _ld_global_nc_prefetch_v4_u32(pa0 + Int64(16))
        w0b0, w0b1, w0b2, w0b3 = _ld_global_nc_prefetch_v4_u32(pb0)
        w0b4, w0b5, w0b6, w0b7 = _ld_global_nc_prefetch_v4_u32(pb0 + Int64(16))
        wa_p0 = (w0a0, w0a1, w0a2, w0a3, w0a4, w0a5, w0a6, w0a7)
        wb_p0 = (w0b0, w0b1, w0b2, w0b3, w0b4, w0b5, w0b6, w0b7)

        if cutlass.const_expr(self.prefetch_chunks >= 2):
            chunk1 = chunk0 + Int32(1)
            off1 = Int64(chunk1) * Int64(128) + Int64(quad * 32)
            pa1 = weight_base + Int64(row_a) * w_row_bytes + off1
            pb1 = weight_base + Int64(row_b) * w_row_bytes + off1
            w1a0, w1a1, w1a2, w1a3 = _ld_global_nc_prefetch_v4_u32(pa1)
            w1a4, w1a5, w1a6, w1a7 = _ld_global_nc_prefetch_v4_u32(pa1 + Int64(16))
            w1b0, w1b1, w1b2, w1b3 = _ld_global_nc_prefetch_v4_u32(pb1)
            w1b4, w1b5, w1b6, w1b7 = _ld_global_nc_prefetch_v4_u32(pb1 + Int64(16))
            wa_p1 = (w1a0, w1a1, w1a2, w1a3, w1a4, w1a5, w1a6, w1a7)
            wb_p1 = (w1b0, w1b1, w1b2, w1b3, w1b4, w1b5, w1b6, w1b7)

        # Prefetch correction_bias / image_bias into L2 during PDL prologue (eliminates cold DRAM miss in final CTA).
        if cutlass.const_expr(self.has_correction_bias):
            if Int32(k_split) == Int32(0) and tid == Int32(0):
                cb_elem_bytes = 2 if self.bias_is_bf16 else 4
                _prefetch_global_l2(
                    Int64(correction_bias_ptr.toint())
                    + Int64(first_e) * Int64(cb_elem_bytes)
                )
        if cutlass.const_expr(self.has_image_bias):
            if Int32(k_split) == Int32(0) and tid == Int32(0):
                cb_elem_bytes = 2 if self.bias_is_bf16 else 4
                _prefetch_global_l2(
                    Int64(image_bias_ptr.toint())
                    + Int64(first_e) * Int64(cb_elem_bytes)
                )

        acc = cute.make_rmem_tensor((self.max_m_tiles, 4), Float32)
        for mt in cutlass.range_constexpr(self.max_m_tiles):
            for e in cutlass.range_constexpr(4):
                acc[mt, e] = Float32(0.0)

        # Wait for preceding PDL producer (e.g. ClusterMhcAllReducePostYNorm) before reading x.
        if cutlass.const_expr(self.use_pdl):
            _pdl_wait()

        # Stage 2: BF16 m16n8k16 Tensor Core GEMV using register-resident prefetched weights.
        self._mma_chunk_64(acc, wa_p0, wb_p0, x_base, off0, group, rows)
        if cutlass.const_expr(self.prefetch_chunks >= 2):
            self._mma_chunk_64(acc, wa_p1, wb_p1, x_base, off1, group, rows)
        if cutlass.const_expr(self.chunks_per_warp > 2):
            for step in cutlass.range_constexpr(2, self.chunks_per_warp):
                chunk = chunk0 + Int32(step)
                off = Int64(chunk) * Int64(128) + Int64(quad * 32)
                pa = weight_base + Int64(row_a) * w_row_bytes + off
                pb = weight_base + Int64(row_b) * w_row_bytes + off
                wa0, wa1, wa2, wa3 = ld_global_nc_v4_u32(pa)
                wa4, wa5, wa6, wa7 = ld_global_nc_v4_u32(pa + Int64(16))
                wb0, wb1, wb2, wb3 = ld_global_nc_v4_u32(pb)
                wb4, wb5, wb6, wb7 = ld_global_nc_v4_u32(pb + Int64(16))
                self._mma_chunk_64(
                    acc,
                    (wa0, wa1, wa2, wa3, wa4, wa5, wa6, wa7),
                    (wb0, wb1, wb2, wb3, wb4, wb5, wb6, wb7),
                    x_base,
                    off,
                    group,
                    rows,
                )

        # Stage 3: CTA-local transposed SMEM warp reduction -> 100% coalesced stores.
        # Each (lane, e) maps 1-to-1 onto (local_row=0..7, local_e=0..15) per m-tile.
        # Layout [mt, warp, local_row, local_e] gives bank-conflict-free 8-warp parallel
        # reduction and 100% coalesced 16-wide stores into partials[n_tile, k_split, row, local_e].
        storage = cutlass.utils.SmemAllocator().allocate(self._shared_storage_cls())
        smem_partials = storage.partials.get_tensor(
            cute.make_layout((self.warps * _LANES * 4 * self.max_m_tiles,))
        )
        is_last = storage.is_last.get_tensor(cute.make_layout((1,)))
        for mt in cutlass.range_constexpr(self.max_m_tiles):
            if Int32(mt * 8) < rows:
                w_base = (mt * self.warps + warp) * Int32(128)
                for e in cutlass.range_constexpr(4):
                    local_e = group + Int32(8 if e >= 2 else 0)
                    local_r = quad * Int32(2) + Int32(e % 2)
                    smem_partials[w_base + local_r * Int32(16) + local_e] = acc[mt, e]
        cute.arch.sync_threads()

        # Stage 3 & 4: Two-level split-K reduction + deadlock-free last-CTA election.
        # Level 1 (per n_tile): only split_k CTAs contend on counters[n_tile]; the last
        # k_split CTA for each n_tile reduces its 16 experts across split_k IN PARALLEL
        # into router_logits[row, feature].
        # Level 2 (across n_blocks): only n_blocks CTAs (24 instead of 120) contend on
        # counters[n_blocks]; the single last CTA reads finalized router_logits once.
        counter_base = Int64(counter_ptr.toint())
        total_elems = rows * Int32(16)
        if cutlass.const_expr(self.split_k == 1):
            elem = tid
            while elem < total_elems:
                r_idx = elem >> Int32(4)
                local_e = elem & Int32(15)
                feat = first_e + local_e
                if feat < Int32(self.experts):
                    mt_idx = r_idx >> Int32(3)
                    lr_idx = r_idx & Int32(7)
                    s_off = (
                        (mt_idx * Int32(self.warps)) * Int32(128)
                        + lr_idx * Int32(16)
                        + local_e
                    )
                    total = Float32(0.0)
                    for w in cutlass.range_constexpr(self.warps):
                        total = total + smem_partials[s_off + Int32(w * 128)]
                    router_logits[Int64(r_idx) * Int64(self.experts) + Int64(feat)] = (
                        total
                    )
                elem = elem + Int32(self.warps * _LANES)
            _fence_acq_rel_gpu()
            cute.arch.sync_threads()
            if tid == Int32(0):
                final_addr = counter_base + Int64(self.n_blocks) * Int64(4)
                prev = _atomic_add_acq_rel_gpu_i32(final_addr, Int32(1))
                if prev == Int32(self.n_blocks - 1):
                    _st_relaxed_gpu_i32(final_addr, Int32(0))
                    is_last[0] = Int32(1)
                else:
                    is_last[0] = Int32(0)
            cute.arch.sync_threads()
        else:
            tile_partials_base = (
                Int64(n_tile) * Int64(self.split_k) * Int64(rows) * Int64(16)
            )
            split_partials_base = tile_partials_base + Int64(k_split) * Int64(
                rows
            ) * Int64(16)
            elem = tid
            while elem < total_elems:
                r_idx = elem >> Int32(4)
                local_e = elem & Int32(15)
                mt_idx = r_idx >> Int32(3)
                lr_idx = r_idx & Int32(7)
                s_off = (
                    (mt_idx * Int32(self.warps)) * Int32(128)
                    + lr_idx * Int32(16)
                    + local_e
                )
                total = Float32(0.0)
                for w in cutlass.range_constexpr(self.warps):
                    total = total + smem_partials[s_off + Int32(w * 128)]
                partials_gmem[split_partials_base + Int64(elem)] = total
                elem = elem + Int32(self.warps * _LANES)

            _fence_acq_rel_gpu()
            cute.arch.sync_threads()
            if tid == Int32(0):
                tile_addr = counter_base + Int64(n_tile) * Int64(4)
                prev_k = _atomic_add_acq_rel_gpu_i32(tile_addr, Int32(1))
                if prev_k == Int32(self.split_k - 1):
                    _st_relaxed_gpu_i32(tile_addr, Int32(0))
                    is_last[0] = Int32(1)
                else:
                    is_last[0] = Int32(0)
            cute.arch.sync_threads()

            # Level 1 winner (1 CTA per n_tile, 24 CTAs in parallel): coalesced reduce split_k -> router_logits.
            if is_last[0] != Int32(0):
                _fence_acq_rel_gpu()
                partials_base = Int64(partials_ptr.toint())
                split_stride_elems = Int64(rows) * Int64(16)
                elem = tid
                while elem < total_elems:
                    r_idx = elem >> Int32(4)
                    local_e = elem & Int32(15)
                    feat = first_e + local_e
                    if feat < Int32(self.experts):
                        acc_f = Float32(0.0)
                        for sp in cutlass.range_constexpr(self.split_k):
                            p_off = (
                                tile_partials_base
                                + Int64(sp) * split_stride_elems
                                + Int64(elem)
                            )
                            acc_f = acc_f + ld_global_cg_f32(
                                partials_base + p_off * Int64(4)
                            )
                        router_logits[
                            Int64(r_idx) * Int64(self.experts) + Int64(feat)
                        ] = acc_f
                    elem = elem + Int32(self.warps * _LANES)
                _fence_acq_rel_gpu()
                cute.arch.sync_threads()
                if tid == Int32(0):
                    final_addr = counter_base + Int64(self.n_blocks) * Int64(4)
                    prev_n = _atomic_add_acq_rel_gpu_i32(final_addr, Int32(1))
                    if prev_n == Int32(self.n_blocks - 1):
                        _st_relaxed_gpu_i32(final_addr, Int32(0))
                        is_last[0] = Int32(2)
                    else:
                        is_last[0] = Int32(0)
                cute.arch.sync_threads()

        # Stage 5: Single final CTA reads finalized router_logits once (12 L2 hits/lane)
        # across warps in parallel & computes Top-K.
        is_final = (
            is_last[0] == Int32(1)
            if cutlass.const_expr(self.split_k == 1)
            else is_last[0] == Int32(2)
        )
        if is_final:
            _fence_acq_rel_gpu()
            logits_base = Int64(router_logits_ptr.toint())
            valid_rows = rows
            if cutlass.const_expr(self.has_valid_tokens):
                valid_rows = Int32(num_valid_tokens[Int64(0)])

            row = warp
            while row < rows:
                out_row_base = Int64(row) * Int64(self.top_k)
                if cutlass.const_expr(self.has_valid_tokens) and row >= valid_rows:
                    if lane < Int32(self.top_k):
                        topk_logits[out_row_base + Int64(lane)] = Float32(0.0)
                        topk_ids[out_row_base + Int64(lane)] = Int32(-1)
                        topk_weights[out_row_base + Int64(lane)] = Float32(0.0)
                else:
                    logits_reg = cute.make_rmem_tensor(
                        (self.experts_per_lane,), Float32
                    )
                    scores_reg = cute.make_rmem_tensor(
                        (self.experts_per_lane,), Float32
                    )
                    packed_reg = cute.make_rmem_tensor((self.experts_per_lane,), Uint64)

                    # Single coalesced pass over finalized router_logits in L2.
                    # When experts is a multiple of 4 (e.g. 384), load 4 contiguous experts/lane
                    # via 128-bit ld.global.cg.v4.f32 (3 loads instead of 12 for E=384!).
                    row_logit_base = Int64(row) * Int64(self.experts)
                    row_max = Float32(-Float32.inf)
                    vec4_e = (self.experts % 4 == 0) and (
                        self.experts_per_lane % 4 == 0
                    )
                    if cutlass.const_expr(vec4_e):
                        v4_iters = self.experts_per_lane // 4
                        for vi in cutlass.range_constexpr(v4_iters):
                            e_base = (Int32(vi * _LANES) + lane) * Int32(4)
                            v0 = Float32(-Float32.inf)
                            v1 = Float32(-Float32.inf)
                            v2 = Float32(-Float32.inf)
                            v3 = Float32(-Float32.inf)
                            if e_base < Int32(self.experts):
                                v0, v1, v2, v3 = _ld_global_cg_v4_f32(
                                    logits_base
                                    + (row_logit_base + Int64(e_base)) * Int64(4)
                                )
                                row_max = fmax_f32(
                                    row_max,
                                    fmax_f32(fmax_f32(v0, v1), fmax_f32(v2, v3)),
                                )
                            logits_reg[vi * 4 + 0] = v0
                            logits_reg[vi * 4 + 1] = v1
                            logits_reg[vi * 4 + 2] = v2
                            logits_reg[vi * 4 + 3] = v3
                    else:
                        for ei in cutlass.range_constexpr(self.experts_per_lane):
                            e_idx = Int32(ei * _LANES) + lane
                            val = Float32(-Float32.inf)
                            if e_idx < Int32(self.experts):
                                val = ld_global_cg_f32(
                                    logits_base
                                    + (row_logit_base + Int64(e_idx)) * Int64(4)
                                )
                                row_max = fmax_f32(row_max, val)
                            logits_reg[ei] = val

                    # Score function matching routing.py (fastmath=False, log1p, div_rn_f32).
                    if cutlass.const_expr(self.score_func == "sigmoid"):
                        for ei in cutlass.range_constexpr(self.experts_per_lane):
                            v = logits_reg[ei]
                            scores_reg[ei] = div_rn_f32(
                                Float32(1.0),
                                Float32(1.0) + cute.math.exp(-v, fastmath=False),
                            )
                    elif cutlass.const_expr(self.score_func == "sqrtsoftplus"):
                        for ei in cutlass.range_constexpr(self.experts_per_lane):
                            v = logits_reg[ei]
                            sp_val = fmax_f32(v, Float32(0.0)) + cute.math.log1p(
                                cute.math.exp(-fabs_f32(v), fastmath=False),
                                fastmath=False,
                            )
                            scores_reg[ei] = cute.math.sqrt(sp_val, fastmath=False)
                    elif cutlass.const_expr(
                        self.has_correction_bias or self.has_image_bias
                    ):
                        row_max = _warp_reduce_max_f32(row_max)
                        finite_max = (row_max > Float32(-Float32.inf)) and (
                            row_max < Float32(Float32.inf)
                        )
                        safe_max = row_max if finite_max else Float32(0.0)
                        exp_sum = Float32(0.0)
                        for ei in cutlass.range_constexpr(self.experts_per_lane):
                            if cutlass.const_expr(vec4_e):
                                e_idx = (Int32((ei // 4) * _LANES) + lane) * Int32(
                                    4
                                ) + Int32(ei % 4)
                            else:
                                e_idx = Int32(ei * _LANES) + lane
                            ev = Float32(0.0)
                            if e_idx < Int32(self.experts) and finite_max:
                                ev = cute.math.exp(
                                    logits_reg[ei] - safe_max, fastmath=False
                                )
                            scores_reg[ei] = ev
                            exp_sum = exp_sum + ev
                        exp_sum = _warp_reduce_sum_f32(exp_sum)
                        has_pos_sum = exp_sum > Float32(0.0)
                        for ei in cutlass.range_constexpr(self.experts_per_lane):
                            scores_reg[ei] = (
                                div_rn_f32(scores_reg[ei], exp_sum)
                                if has_pos_sum
                                else Float32(0.0)
                            )
                    else:
                        for ei in cutlass.range_constexpr(self.experts_per_lane):
                            scores_reg[ei] = logits_reg[ei]

                    # Selection score with optional correction_bias & image_correction_bias,
                    # packed into uint64 (key_u32 << 16 | expert_id) matching routing.py bit-for-bit.
                    is_img = cutlass.Boolean(False)
                    if cutlass.const_expr(self.has_image_bias):
                        is_img = Uint8(image_mask[Int64(row)]) != Uint8(0)

                    vec4_bias = vec4_e and (not self.bias_is_bf16)
                    if cutlass.const_expr(
                        vec4_bias and (self.has_correction_bias or self.has_image_bias)
                    ):
                        cb_base = Int64(correction_bias_ptr.toint())
                        ib_base = Int64(image_bias_ptr.toint())
                        v4_iters = self.experts_per_lane // 4
                        for vi in cutlass.range_constexpr(v4_iters):
                            e_base = (Int32(vi * _LANES) + lane) * Int32(4)
                            b0 = Float32(0.0)
                            b1 = Float32(0.0)
                            b2 = Float32(0.0)
                            b3 = Float32(0.0)
                            if e_base < Int32(self.experts):
                                if cutlass.const_expr(self.has_correction_bias):
                                    b0, b1, b2, b3 = _ld_global_nc_v4_f32(
                                        cb_base + Int64(e_base) * Int64(4)
                                    )
                                if cutlass.const_expr(self.has_image_bias):
                                    if is_img:
                                        b0, b1, b2, b3 = _ld_global_nc_v4_f32(
                                            ib_base + Int64(e_base) * Int64(4)
                                        )
                            bs = (b0, b1, b2, b3)
                            for sub in cutlass.range_constexpr(4):
                                ei = vi * 4 + sub
                                e_idx = e_base + Int32(sub)
                                p_val = Uint64(0)
                                if e_idx < Int32(self.experts):
                                    sel = scores_reg[ei] + bs[sub]
                                    if sel == sel:  # exclude NaN
                                        clean = sel + Float32(0.0)
                                        bits = f32_to_raw_bits(clean)
                                        key_u32 = bits | Uint32(0x80000000)
                                        if (bits & Uint32(0x80000000)) != Uint32(0):
                                            key_u32 = ~bits
                                        p_val = _pack_u64_key_id(key_u32, e_idx)
                                packed_reg[ei] = p_val
                    else:
                        for ei in cutlass.range_constexpr(self.experts_per_lane):
                            if cutlass.const_expr(vec4_e):
                                e_idx = (Int32((ei // 4) * _LANES) + lane) * Int32(
                                    4
                                ) + Int32(ei % 4)
                            else:
                                e_idx = Int32(ei * _LANES) + lane
                            p_val = Uint64(0)
                            if e_idx < Int32(self.experts):
                                sel = scores_reg[ei]
                                if cutlass.const_expr(self.has_correction_bias):
                                    sel = sel + Float32(correction_bias[Int64(e_idx)])
                                if cutlass.const_expr(self.has_image_bias):
                                    if is_img:
                                        sel = scores_reg[ei] + Float32(
                                            image_bias[Int64(e_idx)]
                                        )
                                if sel == sel:  # exclude NaN
                                    clean = sel + Float32(0.0)
                                    bits = f32_to_raw_bits(clean)
                                    key_u32 = bits | Uint32(0x80000000)
                                    if (bits & Uint32(0x80000000)) != Uint32(0):
                                        key_u32 = ~bits
                                    p_val = _pack_u64_key_id(key_u32, e_idx)
                            packed_reg[ei] = p_val

                    # Select top_k into lanes 0..top_k-1 (zero dynamic rmem indexing!).
                    qnan = u32_as_f32(Uint32(0x7FC00000))
                    slot_id = Int32(-1)
                    slot_logit = qnan
                    slot_score = Float32(0.0)
                    for slot in cutlass.range_constexpr(self.top_k):
                        best_local = Uint64(0)
                        for ei in cutlass.range_constexpr(self.experts_per_lane):
                            best_local = _max_u64(best_local, packed_reg[ei])
                        best = _warp_reduce_max_u64(best_local)
                        has_best = best != Uint64(0)
                        best_id = (
                            Int32(best & Uint64(0xFFFF)) if has_best else Int32(-1)
                        )
                        hit_logit = Float32(0.0)
                        hit_score = Float32(0.0)
                        if has_best:
                            for ei in cutlass.range_constexpr(self.experts_per_lane):
                                if packed_reg[ei] == best:
                                    hit_logit = logits_reg[ei]
                                    hit_score = scores_reg[ei]
                                    packed_reg[ei] = Uint64(0)
                        owner_lane = (
                            (best_id >> Int32(2)) & Int32(31)
                            if cutlass.const_expr(vec4_e)
                            else (best_id & Int32(31))
                        )
                        bcast_logit = Float32(
                            cute.arch.shuffle_sync(hit_logit, owner_lane)
                        )
                        bcast_score = Float32(
                            cute.arch.shuffle_sync(hit_score, owner_lane)
                        )
                        if lane == Int32(slot):
                            slot_id = best_id
                            if has_best:
                                slot_logit = bcast_logit
                                slot_score = bcast_score
                            else:
                                slot_logit = qnan
                                slot_score = Float32(0.0)

                    # Finalize top-k weights (matching routing.py lines 98-115).
                    in_topk = lane < Int32(self.top_k)
                    filled = in_topk and (slot_id >= Int32(0))
                    w_val = Float32(0.0)
                    if cutlass.const_expr(
                        self.score_func == "sigmoid"
                        or self.score_func == "sqrtsoftplus"
                    ):
                        w_val = slot_score if filled else Float32(0.0)
                        if cutlass.const_expr(
                            self.renormalize
                            and (self.top_k > 1 or self.score_func == "sigmoid")
                        ):
                            w_sum = _warp_reduce_sum_f32(w_val)
                            w_val = div_rn_f32(w_val, w_sum + Float32(1e-20))
                    elif cutlass.const_expr(self.renormalize):
                        ml = slot_logit if filled else Float32(-Float32.inf)
                        m_max = _warp_reduce_max_f32(ml)
                        finite_max = (m_max > Float32(-Float32.inf)) and (
                            m_max < Float32(Float32.inf)
                        )
                        safe_max = m_max if finite_max else Float32(0.0)
                        el = (
                            cute.math.exp(ml - safe_max, fastmath=False)
                            if (filled and finite_max)
                            else Float32(0.0)
                        )
                        el_sum = _warp_reduce_sum_f32(el)
                        w_val = (
                            div_rn_f32(el, el_sum)
                            if (el_sum > Float32(0.0))
                            else Float32(0.0)
                        )
                    else:
                        w_val = slot_logit if filled else Float32(0.0)

                    w_val = w_val * routed_scaling_factor if filled else Float32(0.0)
                    if in_topk:
                        topk_logits[out_row_base + Int64(lane)] = slot_logit
                        topk_ids[out_row_base + Int64(lane)] = slot_id
                        topk_weights[out_row_base + Int64(lane)] = w_val

                row = row + Int32(self.warps)

        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


@program_cache
def compile_fused_router_topk(
    ordinal: int,
    hidden: int,
    experts: int,
    top_k: int,
    *,
    max_rows: int = 16,
    split_k: int | None = None,
    score_func: str = "sigmoid",
    renormalize: bool = True,
    has_correction_bias: bool = True,
    has_image_bias: bool = False,
    has_valid_tokens: bool = False,
    bias_dtype: torch.dtype = torch.float32,
    use_pdl: bool = True,
):
    """Compile and cache a single-launch SM120 ``FusedRouterTopKKernel`` runner."""
    hidden = int(hidden)
    experts = int(experts)
    top_k = int(top_k)
    max_rows = int(max_rows)
    if bias_dtype not in (torch.float32, torch.bfloat16):
        raise ValueError(
            f"correction bias dtype must be float32 or bfloat16, got {bias_dtype}"
        )
    bias_is_bf16 = bias_dtype == torch.bfloat16
    bias_cute_dt = BFloat16 if bias_is_bf16 else Float32
    if split_k is None:
        sm_count = int(get_active_sm_count(ordinal))
        eff_split_k = fused_router_topk_split_k(hidden, experts, sm_count)
    else:
        eff_split_k = int(split_k)

    kernel = FusedRouterTopKKernel(
        hidden,
        experts,
        top_k,
        max_rows=max_rows,
        split_k=eff_split_k,
        score_func=score_func,
        renormalize=renormalize,
        has_correction_bias=has_correction_bias,
        has_image_bias=has_image_bias,
        has_valid_tokens=has_valid_tokens,
        bias_is_bf16=bias_is_bf16,
        use_pdl=use_pdl,
    )
    logits_align = 16 if (experts % 4 == 0 and kernel.experts_per_lane % 4 == 0) else 4
    fake = (
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=logits_align),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(bias_cute_dt, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(bias_cute_dt, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=1),
        make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=4),
        Float32(1.0),
        Int32(1),
    )
    key = (
        hidden,
        experts,
        top_k,
        max_rows,
        eff_split_k,
        score_func,
        bool(renormalize),
        bool(has_correction_bias),
        bool(has_image_bias),
        bool(has_valid_tokens),
        "bf16" if bias_is_bf16 else "fp32",
        bool(use_pdl),
    )
    with torch.cuda.device(ordinal):
        raw = b12x_compile(
            kernel,
            *fake,
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key("moe.fused_router_topk", 8, key),
        )

    def _validate_tensor(
        tensor: torch.Tensor,
        name: str,
        dtypes: tuple[torch.dtype, ...],
        *,
        align: int = 1,
        min_numel: int = 1,
    ) -> None:
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if tensor.dtype not in dtypes:
            raise ValueError(f"{name} must have dtype in {dtypes}, got {tensor.dtype}")
        if not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
        if tensor.numel() < min_numel:
            raise ValueError(
                f"{name} needs at least {min_numel} elements, got {tensor.numel()}"
            )
        if align > 1 and not hasattr(tensor, "fake_mode") and tensor.data_ptr() % align:
            raise ValueError(f"{name} requires {align}-byte alignment")

    def run(
        x: torch.Tensor,
        weight: torch.Tensor,
        partials: torch.Tensor,
        arrive_counter: torch.Tensor,
        topk_logits: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        router_logits: torch.Tensor | None = None,
        correction_bias: torch.Tensor | None = None,
        image_correction_bias: torch.Tensor | None = None,
        image_mask: torch.Tensor | None = None,
        num_valid_tokens: torch.Tensor | None = None,
        routed_scaling_factor: float = 1.0,
        stream=None,
    ) -> None:
        rows = int(x.shape[0])
        if rows == 0:
            return
        if rows > max_rows:
            raise ValueError(
                f"FusedRouterTopK compiled for max_rows={max_rows}, got {rows}"
            )
        if x.ndim != 2 or int(x.shape[1]) != hidden:
            raise ValueError(
                f"x must have shape (rows, {hidden}), got {tuple(x.shape)}"
            )
        if weight.ndim != 2 or tuple(weight.shape) != (experts, hidden):
            raise ValueError(
                f"weight must have shape ({experts}, {hidden}), got {tuple(weight.shape)}"
            )
        _validate_tensor(x, "x", (torch.bfloat16,), align=16, min_numel=rows * hidden)
        _validate_tensor(
            weight, "weight", (torch.bfloat16,), align=16, min_numel=experts * hidden
        )
        min_partials = (
            kernel.n_blocks * eff_split_k * rows * 16 if eff_split_k > 1 else 0
        )
        _validate_tensor(
            partials, "partials", (torch.float32,), align=16, min_numel=min_partials
        )
        min_counters = kernel.n_blocks + 1
        _validate_tensor(
            arrive_counter,
            "arrive_counter",
            (torch.int32,),
            align=4,
            min_numel=min_counters,
        )
        if router_logits is None:
            raise ValueError("router_logits buffer [rows, experts] float32 is required")
        _validate_tensor(
            router_logits,
            "router_logits",
            (torch.float32,),
            align=logits_align,
            min_numel=rows * experts,
        )
        _validate_tensor(
            topk_logits,
            "topk_logits",
            (torch.float32,),
            align=4,
            min_numel=rows * top_k,
        )
        _validate_tensor(
            topk_ids, "topk_ids", (torch.int32,), align=4, min_numel=rows * top_k
        )
        _validate_tensor(
            topk_weights,
            "topk_weights",
            (torch.float32,),
            align=4,
            min_numel=rows * top_k,
        )
        bias_align = 16 if (not bias_is_bf16 and logits_align == 16) else 4
        if has_correction_bias:
            if correction_bias is None:
                raise ValueError(
                    "correction_bias is required when compiled with has_correction_bias=True"
                )
            _validate_tensor(
                correction_bias,
                "correction_bias",
                (bias_dtype,),
                align=bias_align,
                min_numel=experts,
            )
            cb_t = correction_bias
        else:
            cb_t = partials
        if has_image_bias:
            if image_correction_bias is None:
                raise ValueError(
                    "image_correction_bias is required when compiled with has_image_bias=True"
                )
            if image_mask is None:
                raise ValueError(
                    "image_mask is required when compiled with has_image_bias=True"
                )
            _validate_tensor(
                image_correction_bias,
                "image_correction_bias",
                (bias_dtype,),
                align=bias_align,
                min_numel=experts,
            )
            _validate_tensor(
                image_mask,
                "image_mask",
                (torch.uint8, torch.bool),
                align=1,
                min_numel=rows,
            )
            ib_t = image_correction_bias
            im_t = image_mask
        else:
            ib_t = partials
            im_t = arrive_counter
        if has_valid_tokens:
            if num_valid_tokens is None:
                raise ValueError(
                    "num_valid_tokens is required when compiled with has_valid_tokens=True"
                )
            _validate_tensor(
                num_valid_tokens,
                "num_valid_tokens",
                (torch.int32,),
                align=4,
                min_numel=1,
            )
            vt_t = num_valid_tokens
        else:
            vt_t = arrive_counter
        rl_t = router_logits
        stream_int = cuda_stream_to_int(stream)
        cs = cuda_stream_from_int_or_current(stream_int)
        run_compiled(
            raw,
            (
                make_ptr(
                    BFloat16, x.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
                ),
                make_ptr(
                    BFloat16,
                    weight.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Float32,
                    partials.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Int32,
                    arrive_counter.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                ),
                make_ptr(
                    Float32,
                    rl_t.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=logits_align,
                ),
                make_ptr(
                    Float32,
                    topk_logits.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                ),
                make_ptr(
                    Int32, topk_ids.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
                ),
                make_ptr(
                    Float32,
                    topk_weights.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                ),
                make_ptr(
                    bias_cute_dt,
                    cb_t.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                ),
                make_ptr(
                    bias_cute_dt,
                    ib_t.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                ),
                make_ptr(
                    Uint8, im_t.data_ptr(), cute.AddressSpace.gmem, assumed_align=1
                ),
                make_ptr(
                    Int32, vt_t.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
                ),
                Float32(float(routed_scaling_factor)),
                Int32(rows),
                cs,
            ),
        )

    run.split_k = eff_split_k
    run.n_blocks = kernel.n_blocks
    run.total_ctas = kernel.total_ctas
    return attach_programs(run, raw)


__all__ = [
    "FUSED_ROUTER_TOPK_MAX_EXPERTS",
    "FUSED_ROUTER_TOPK_MAX_K",
    "FUSED_ROUTER_TOPK_MAX_ROWS",
    "FusedRouterTopKKernel",
    "compile_fused_router_topk",
    "fused_router_topk_counter_shape",
    "fused_router_topk_partials_shape",
    "fused_router_topk_split_k",
    "supports_fused_router_topk",
]
