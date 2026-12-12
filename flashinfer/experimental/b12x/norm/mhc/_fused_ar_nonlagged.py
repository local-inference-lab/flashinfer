"""SM120 two-kernel PDL fused PCIe Lamport AllReduce + non-lagged mHC post_pre + RMSNorm.

For non-lagged hyperconnections (``pre_mix=None``, as used by GLM-5.3), the branch
input ``y = RMSNorm(contract(pre, residual_out))`` depends on ``pre`` from
``fn @ residual_out``, so the split-lagged two-stage overlap does not apply.

This module fuses the boundary into two SM120 PDL-chained kernels for ``M <= 128``
without software GPU barriers:

1. ``AllReduceMhcNonLaggedPartialKernel`` (``grid=(grid_m, splits, 1)``):
   - Launches 1-hop Lamport-sentinel PCIe AllReduce pushes upfront (with optional
     BF16 ``input_addend`` such as MoE routed + shared), matching ``OneshotAllReduce``
     canonical rank-order FP32 summation and BF16 rounding.
   - Overlaps ``cp.async`` preload of ``fn`` (``[24, 4*H]`` FP32) and ``residual``
     (``[M, 4, H]`` BF16) while peer PCIe TLPs are in flight.
   - Computes the in-register mHC post-update -> ``residual_out`` (write-back
     ``.wb`` store kept warm in L2), accumulates the residual squared norm, and
     executes compensated TF32 ``m16n8k8`` MMA into ``[M, 25, splits]`` partials.
   - Releases ``NonLaggedGramFinalizeKernel`` via ``griddepcontrol_launch_dependents``.

2. ``NonLaggedGramFinalizeKernel`` (``grid=(2, M, 1)``):
   - Preloads static ``norm_weight``, ``scale``, and ``bias`` before
     ``griddepcontrol_wait`` so dependent CTAs hide launch and weight latency.
   - Launches 1 Y-norm CTA (reducing the 5 columns needed for ``pre``, overlapping
     L2 reads of ``residual_out``, and accumulating the RMSNorm squared norm directly
     from the BF16-rounded contracted values to avoid Gram-matrix cancellation) and
     1 dedicated Sinkhorn CTA (computing ``post_out`` and 20-iteration Sinkhorn
     ``comb_out`` on a separate SM so ``y`` never waits on Sinkhorn).
   - Optionally releases downstream consumers via ``griddepcontrol_launch_dependents``.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint32, const_expr

from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile, run_compiled
from b12x._lib.intrinsics.memory import (
    cp_async4_shared_global,
    cp_async_u32_shared_global,
    ld_global_v4_u32,
    shared_ptr_to_u32,
    st_global_v4_u32,
    st_shared_v4_u32,
    u32_as_f32,
)
from b12x._lib.intrinsics.mma import tf32_mma_m16n8k8_f32
from b12x._lib.intrinsics.packed import f32_to_raw_bits, f32_to_tf32_bits
from b12x._lib.program_cache import program_cache
from b12x._lib.utils.device import (
    cuda_stream_from_int_or_current,
    current_cuda_stream,
    record_min_compute_sms,
)
from b12x._lib.utils.pointers import make_ptr
from b12x.comm.pcie._cute_intrinsics import (
    add_bf16x2,
    ld_global_f32,
    ld_relaxed_gpu_u32,
    ld_relaxed_sys_global_v4_u32,
    pack_f32x2_to_bf16x2,
    plain_graph_epoch_arrive,
    st_relaxed_sys_global_v4_u32,
    sync_threads_after_u32,
    unpack_bf16x2,
)
from b12x.comm.pcie._oneshot_cute import (
    _MAX_RANKS,
    _PLAIN_GRAPH_ARRIVED_OFFSET,
    _PLAIN_GRAPH_EPOCH_OFFSET,
)

from ._fused_tf32 import _pack_bf16_pair, _st_global_wb_v4_u32
from ._kernels import (
    _contract_four,
    _tf32_residual_bits,
    _warp_allreduce_sum,
    _warp_column4_allreduce_sum,
    _warp_quad_allreduce_max,
    _warp_quad_allreduce_sum,
)
from ._split_lagged import (
    CLUSTER_AR_MHC_WORLD_SIZES,
    _available_sm_count,
    _encode_bf16_sentinel_word,
    oneshot_channel_sentinel_params,
)

NONLAGGED_AR_MHC_MAX_TOKENS = 128
NONLAGGED_AR_MHC_HIDDEN_SIZES = (4096, 5120, 7168)
NONLAGGED_AR_MHC_PARTIAL_COLS = 25


def nonlagged_ar_mhc_tile_and_splits(
    tokens: int, hidden_size: int, sm_count: int
) -> tuple[int, int]:
    """Select ``(tile_m, splits)`` ensuring full-grid SM residency for Lamport push/wait."""
    tokens = int(tokens)
    hidden_size = int(hidden_size)
    sm_count = int(sm_count)
    total_steps = hidden_size // 32
    if tokens <= 16:
        tile_m = 16
    elif tokens <= 32:
        tile_m = 32
    else:
        tile_m = 64
    grid_m = (tokens + tile_m - 1) // tile_m
    max_splits = sm_count // grid_m
    best = 0
    for cand in (total_steps, total_steps // 2, 128, 64, 32):
        if cand > 0 and total_steps % cand == 0 and cand <= max_splits:
            if cand > best:
                best = cand
    if best == 0:
        for cand in range(min(total_steps, max_splits), 0, -1):
            if total_steps % cand == 0:
                best = cand
                break
    return tile_m, best


def supports_nonlagged_allreduce_mhc(
    device: torch.device,
    max_tokens: int,
    hidden_size: int,
    norm_dtype: torch.dtype,
    world_size: int,
    *,
    stream: object | None = None,
    available_sms: int | None = None,
) -> bool:
    """Return True when two-kernel PDL fused AllReduce + non-lagged mHC is supported."""
    if device.type != "cuda":
        return False
    major, _ = torch.cuda.get_device_capability(device)
    if major < 12:
        return False
    max_tokens_i = int(max_tokens)
    hidden_i = int(hidden_size)
    if not (
        1 <= max_tokens_i <= NONLAGGED_AR_MHC_MAX_TOKENS
        and hidden_i in NONLAGGED_AR_MHC_HIDDEN_SIZES
        and norm_dtype in (torch.bfloat16, torch.float32)
        and int(world_size) in CLUSTER_AR_MHC_WORLD_SIZES
    ):
        return False
    sm_count = _available_sm_count(device, stream=stream, available_sms=available_sms)
    if sm_count is None or sm_count < 36:
        return False
    tile_m, splits = nonlagged_ar_mhc_tile_and_splits(max_tokens_i, hidden_i, sm_count)
    grid_m = (max_tokens_i + tile_m - 1) // tile_m
    return splits > 0 and grid_m * splits <= sm_count


def nonlagged_ar_mhc_partials_shape(
    tokens: int, hidden_size: int, sm_count: int
) -> tuple[int, int, int]:
    _, splits = nonlagged_ar_mhc_tile_and_splits(tokens, hidden_size, sm_count)
    return (int(tokens), NONLAGGED_AR_MHC_PARTIAL_COLS, int(splits))


def _validate_nonlagged_ar_mhc_geometry(
    hidden: int,
    world_size: int,
    rank: int,
    *,
    has_allreduce: bool,
    max_tokens: int | None = None,
    norm_dtype: torch.dtype | None = None,
    sinkhorn_iters: int | None = None,
) -> None:
    if hidden not in NONLAGGED_AR_MHC_HIDDEN_SIZES or hidden % 32 != 0:
        raise ValueError(
            f"hidden must be one of {sorted(NONLAGGED_AR_MHC_HIDDEN_SIZES)}, got {hidden}"
        )
    if has_allreduce:
        if world_size not in CLUSTER_AR_MHC_WORLD_SIZES:
            raise ValueError(
                f"world_size must be one of {sorted(CLUSTER_AR_MHC_WORLD_SIZES)}, got {world_size}"
            )
    elif world_size < 1:
        raise ValueError(f"world_size must be >= 1, got {world_size}")
    if not (0 <= rank < world_size):
        raise ValueError(f"rank ({rank}) must be in [0, {world_size})")
    if max_tokens is not None and not (1 <= max_tokens <= NONLAGGED_AR_MHC_MAX_TOKENS):
        raise ValueError(
            f"max_tokens must be in [1, {NONLAGGED_AR_MHC_MAX_TOKENS}], got {max_tokens}"
        )
    if norm_dtype is not None and norm_dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(
            f"norm_dtype must be torch.bfloat16 or torch.float32, got {norm_dtype}"
        )
    if sinkhorn_iters is not None and sinkhorn_iters < 1:
        raise ValueError(f"sinkhorn_iters must be >= 1, got {sinkhorn_iters}")


class AllReduceMhcNonLaggedPartialKernel:
    """Stage 1 PDL kernel: Lamport PCIe AllReduce + mHC post-update + TF32 MMA partials."""

    def __init__(
        self,
        hidden: int,
        world_size: int,
        rank: int,
        tile_m: int,
        splits: int,
        *,
        has_allreduce: bool = True,
        has_addend: bool = False,
        device_slot_selection: bool = True,
        slot_bias: int = 0,
        use_pdl: bool = True,
    ):
        self.hidden = int(hidden)
        self.world_size = int(world_size)
        self.rank = int(rank)
        self.tile_m = int(tile_m)
        self.splits = int(splits)
        self.has_allreduce = bool(has_allreduce)
        _validate_nonlagged_ar_mhc_geometry(
            self.hidden,
            self.world_size,
            self.rank,
            has_allreduce=self.has_allreduce,
        )
        self.total_steps = self.hidden // 32
        if self.tile_m not in (16, 32, 64):
            raise ValueError(f"tile_m must be in (16, 32, 64), got {self.tile_m}")
        if self.splits <= 0 or self.total_steps % self.splits != 0:
            raise ValueError(
                f"splits ({self.splits}) must divide hidden // 32 ({self.total_steps})"
            )
        self.steps_per_split = self.total_steps // self.splits
        self.packs = self.hidden // 8
        self.has_addend = bool(has_addend)
        self.device_slot_selection = bool(device_slot_selection) and self.has_allreduce
        self.slot_bias = int(slot_bias) & 1 if self.device_slot_selection else 0
        self.use_pdl = bool(use_pdl)

        self.num_warps = 12 if self.tile_m == 64 else 8
        self.num_threads = self.num_warps * 32
        self.load_warps = self.tile_m // 8
        self.b_iters = (24 * 128) // (self.num_threads * 4)
        self.k_split_mma = self.tile_m == 16

    @cute.jit
    def __call__(
        self,
        peer_ptrs: cute.Pointer,
        signal_ptrs: cute.Pointer,
        x_ptr: cute.Pointer,
        addend_ptr: cute.Pointer,
        res_ptr: cute.Pointer,
        prev_post_ptr: cute.Pointer,
        prev_comb_ptr: cute.Pointer,
        fn_ptr: cute.Pointer,
        partials_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        shard_packs: Int64,
        payload_ready_region_packs: Int64,
        tokens: Int32,
        stream: cuda.CUstream,
    ):
        grid_m = (tokens + Int32(self.tile_m - 1)) // Int32(self.tile_m)
        self.kernel(
            peer_ptrs,
            signal_ptrs,
            x_ptr,
            addend_ptr,
            res_ptr,
            cute.make_tensor(prev_post_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            cute.make_tensor(prev_comb_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            fn_ptr,
            cute.make_tensor(partials_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            out_ptr,
            shard_packs,
            payload_ready_region_packs,
            tokens,
        ).launch(
            grid=(grid_m, self.splits, 1),
            block=(self.num_threads, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def _load_b(self, fn_base: Int64, bbase: Uint32, hbase: Int32):
        tid, _, _ = cute.arch.thread_idx()
        for i in cutlass.range_constexpr(self.b_iters):
            linear = i * (self.num_threads * 4) + tid * 4
            n, k = linear // 128, linear % 128
            src = (
                Int64(n) * Int64(4 * self.hidden)
                + Int64(k // 32) * Int64(self.hidden)
                + Int64(hbase + k % 32)
            )
            dst = bbase + Uint32((n * 132 + k) * 4)
            address = fn_base + src * Int64(4)
            if (address & Int64(15)) == Int64(0):
                cp_async4_shared_global(dst, address)
            else:
                for part in cutlass.range_constexpr(4):
                    cp_async_u32_shared_global(
                        dst + Uint32(part * 4), address + Int64(part * 4)
                    )
        cute.arch.cp_async_commit_group()

    @cute.kernel
    def kernel(
        self,
        peer_ptrs: cute.Pointer,
        signal_ptrs: cute.Pointer,
        x_ptr: cute.Pointer,
        addend_ptr: cute.Pointer,
        res_ptr: cute.Pointer,
        prev_post: cute.Tensor,
        prev_comb: cute.Tensor,
        fn_ptr: cute.Pointer,
        partials: cute.Tensor,
        out_ptr: cute.Pointer,
        shard_packs: Int64,
        payload_ready_region_packs: Int64,
        tokens: Int32,
    ):
        tile, split, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        gdim_x, gdim_y, _ = cute.arch.grid_dim()
        lane, warp = tid % 32, tid // 32

        smem = utils.SmemAllocator()
        a = smem.allocate_tensor(
            BFloat16,
            cute.make_layout((self.tile_m, 128), stride=(136, 1)),
            16,
        )
        b = smem.allocate_tensor(
            Float32,
            cute.make_layout((24, 128), stride=(132, 1)),
            16,
        )
        if const_expr(self.k_split_mma):
            half_sum = smem.allocate_tensor(
                Float32,
                cute.make_layout((16, 24), stride=(24, 1)),
                16,
            )
        else:
            half_sum = smem.allocate_tensor(
                Float32,
                cute.make_layout((1, 1), stride=(1, 1)),
                16,
            )

        abase = shared_ptr_to_u32(a.iterator)
        bbase = shared_ptr_to_u32(b.iterator)

        slot_table = peer_ptrs
        self_signal = Int64(0)
        generation = Uint32(0)
        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        if const_expr(self.device_slot_selection):
            self_signal = Int64(signal_ptrs[self.rank])
            generation = ld_relaxed_gpu_u32(
                self_signal + Int64(_PLAIN_GRAPH_EPOCH_OFFSET)
            )
            slot = (generation + Uint32(self.slot_bias)) % Uint32(2)
            slot_table = peer_ptrs + Int64(slot) * Int64(_MAX_RANKS)

        row_bytes = Int64(self.hidden * 2)
        x_base = Int64(x_ptr.toint())
        addend_base = Int64(addend_ptr.toint())
        res_base = Int64(res_ptr.toint())
        out_base = Int64(out_ptr.toint())
        fn_base = Int64(fn_ptr.toint())
        region_bytes = payload_ready_region_packs * Int64(16)
        split_hbase = split * Int32(self.steps_per_split * 32)

        # Fire all Lamport peer pushes immediately at kernel entry (before epoch arrival,
        # prev_post/prev_comb loads, or fn cp.async) so peer PCIe TLPs are on the wire at t=0.
        self_enc_buf = cute.make_rmem_tensor((self.steps_per_split, 4), Uint32)
        if const_expr(self.has_allreduce):
            if warp < self.load_warps:
                qrow, qcol = lane // 4, lane % 4
                localrow = warp * Int32(8) + qrow
                row = tile * Int32(self.tile_m) + localrow
                if row < tokens:
                    for step in cutlass.range_constexpr(self.steps_per_split):
                        hbase = split_hbase + Int32(step * 32)
                        pack = (hbase // Int32(8)) + qcol
                        pack_idx = Int64(row) * Int64(self.packs) + Int64(pack)
                        boff = Int64(row) * row_bytes + Int64(pack) * Int64(16)
                        lw = ld_global_v4_u32(x_base + boff)
                        if const_expr(self.has_addend):
                            ew = ld_global_v4_u32(addend_base + boff)
                            e0 = _encode_bf16_sentinel_word(add_bf16x2(lw[0], ew[0]))
                            e1 = _encode_bf16_sentinel_word(add_bf16x2(lw[1], ew[1]))
                            e2 = _encode_bf16_sentinel_word(add_bf16x2(lw[2], ew[2]))
                            e3 = _encode_bf16_sentinel_word(add_bf16x2(lw[3], ew[3]))
                        else:
                            e0 = _encode_bf16_sentinel_word(lw[0])
                            e1 = _encode_bf16_sentinel_word(lw[1])
                            e2 = _encode_bf16_sentinel_word(lw[2])
                            e3 = _encode_bf16_sentinel_word(lw[3])
                        self_enc_buf[step, 0] = e0
                        self_enc_buf[step, 1] = e1
                        self_enc_buf[step, 2] = e2
                        self_enc_buf[step, 3] = e3
                        self_shard_off = (
                            Int64(self.rank) * shard_packs + pack_idx
                        ) * Int64(16)
                        for peer_index in cutlass.range_constexpr(1, self.world_size):
                            target = (self.rank + peer_index) % self.world_size
                            dst_addr = (
                                Int64(slot_table[target])
                                + region_bytes
                                + self_shard_off
                            )
                            st_relaxed_sys_global_v4_u32(dst_addr, e0, e1, e2, e3)

        # Start first step's fn cp.async immediately while peer PCIe TLPs are in flight.
        if const_expr(self.steps_per_split == 1):
            self._load_b(fn_base, bbase, split_hbase)

        # Preload prev_post and prev_comb once per row in load_warps (overlapped with PCIe RTT).
        p0, p1, p2, p3 = Float32(0), Float32(0), Float32(0), Float32(0)
        c_vals = cute.make_rmem_tensor(cute.make_layout((16,)), Float32)
        c_vals.fill(0.0)
        if warp < self.load_warps:
            qrow, qcol = lane // 4, lane % 4
            row = tile * Int32(self.tile_m) + warp * Int32(8) + qrow
            in_bounds = row < tokens
            qbase = qrow * Int32(4)
            p_lane = (
                Float32(prev_post[Int64(row) * Int64(4) + Int64(qcol)])
                if in_bounds
                else Float32(0)
            )
            p0 = Float32(cute.arch.shuffle_sync(p_lane, qbase))
            p1 = Float32(cute.arch.shuffle_sync(p_lane, qbase + Int32(1)))
            p2 = Float32(cute.arch.shuffle_sync(p_lane, qbase + Int32(2)))
            p3 = Float32(cute.arch.shuffle_sync(p_lane, qbase + Int32(3)))
            for sr in cutlass.range_constexpr(4):
                c_lane = (
                    Float32(
                        prev_comb[Int64(row) * Int64(16) + Int64(sr * 4) + Int64(qcol)]
                    )
                    if in_bounds
                    else Float32(0)
                )
                for dc in cutlass.range_constexpr(4):
                    c_vals[sr * 4 + dc] = Float32(
                        cute.arch.shuffle_sync(c_lane, qbase + Int32(dc))
                    )

        sq_r_acc = Float32(0.0)
        total = cute.make_rmem_tensor((4,), Float32)
        total.fill(0.0)

        group, sub = lane // 4, lane % 4
        if const_expr(self.k_split_mma):
            k_half = warp // 3
            n_grp = warp % 3
            row0, row1 = group, group + Int32(8)
            mix = n_grp * Int32(8) + group
        else:
            k_half = Int32(0)
            n_grp = warp % 3
            row0, row1 = (
                (warp // 3) * Int32(16) + group,
                (warp // 3) * Int32(16) + group + Int32(8),
            )
            mix = n_grp * Int32(8) + group

        for step in cutlass.range_constexpr(self.steps_per_split):
            hbase = split_hbase + Int32(step * 32)
            if const_expr(self.steps_per_split > 1):
                self._load_b(fn_base, bbase, hbase)

            if warp < self.load_warps:
                qrow, qcol = lane // 4, lane % 4
                localrow = warp * Int32(8) + qrow
                row = tile * Int32(self.tile_m) + localrow
                in_bounds = row < tokens
                pack = (hbase // Int32(8)) + qcol
                h8_bytes = Int64(pack) * Int64(16)
                row_res_off = Int64(row) * Int64(4) * row_bytes + h8_bytes
                row_x_off = Int64(row) * row_bytes + h8_bytes

                o0w = cute.make_rmem_tensor((4,), Uint32)
                o1w = cute.make_rmem_tensor((4,), Uint32)
                o2w = cute.make_rmem_tensor((4,), Uint32)
                o3w = cute.make_rmem_tensor((4,), Uint32)
                local_sq = Float32(0.0)

                if in_bounds:
                    r0w = ld_global_v4_u32(res_base + row_res_off)
                    r1w = ld_global_v4_u32(res_base + row_res_off + row_bytes)
                    r2w = ld_global_v4_u32(
                        res_base + row_res_off + Int64(2) * row_bytes
                    )
                    r3w = ld_global_v4_u32(
                        res_base + row_res_off + Int64(3) * row_bytes
                    )
                    xw = cute.make_rmem_tensor((4,), Uint32)
                    if const_expr(self.has_allreduce):
                        pack_idx = Int64(row) * Int64(self.packs) + Int64(pack)
                        local_base = Int64(slot_table[self.rank]) + region_bytes
                        incoming_words = cute.make_rmem_tensor(
                            (self.world_size, 4), Uint32
                        )
                        incoming_words[self.rank, 0] = self_enc_buf[step, 0]
                        incoming_words[self.rank, 1] = self_enc_buf[step, 1]
                        incoming_words[self.rank, 2] = self_enc_buf[step, 2]
                        incoming_words[self.rank, 3] = self_enc_buf[step, 3]
                        waiting = cutlass.Boolean(True)
                        while waiting:
                            waiting = cutlass.Boolean(False)
                            for peer_index in cutlass.range_constexpr(
                                1, self.world_size
                            ):
                                peer = (self.rank + peer_index) % self.world_size
                                addr = local_base + (
                                    Int64(peer) * shard_packs + pack_idx
                                ) * Int64(16)
                                words = ld_relaxed_sys_global_v4_u32(addr)
                                for wd in cutlass.range_constexpr(4):
                                    incoming_words[peer, wd] = words[wd]
                                    waiting = (
                                        waiting
                                        | ((words[wd] & Uint32(0xFFFF)) == Uint32(0))
                                        | (
                                            (words[wd] & Uint32(0xFFFF0000))
                                            == Uint32(0)
                                        )
                                    )
                        for peer_index in cutlass.range_constexpr(1, self.world_size):
                            peer = (self.rank + peer_index) % self.world_size
                            addr = local_base + (
                                Int64(peer) * shard_packs + pack_idx
                            ) * Int64(16)
                            st_relaxed_sys_global_v4_u32(
                                addr, Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                            )
                        for wd in cutlass.range_constexpr(4):
                            acc_lo = Float32(0.0)
                            acc_hi = Float32(0.0)
                            for peer in cutlass.range_constexpr(self.world_size):
                                lo, hi = unpack_bf16x2(incoming_words[peer, wd])
                                if const_expr(peer == 0):
                                    acc_lo = lo
                                    acc_hi = hi
                                else:
                                    acc_lo = acc_lo + lo
                                    acc_hi = acc_hi + hi
                            xw[wd] = pack_f32x2_to_bf16x2(acc_lo, acc_hi)
                    else:
                        lw = ld_global_v4_u32(x_base + row_x_off)
                        if const_expr(self.has_addend):
                            ew = ld_global_v4_u32(addend_base + row_x_off)
                            for wd in cutlass.range_constexpr(4):
                                xw[wd] = add_bf16x2(lw[wd], ew[wd])
                        else:
                            for wd in cutlass.range_constexpr(4):
                                xw[wd] = lw[wd]

                    for wd in cutlass.range_constexpr(4):
                        xv_lo = u32_as_f32(xw[wd] << Uint32(16))
                        xv_hi = u32_as_f32(xw[wd] & Uint32(0xFFFF0000))
                        r0_lo = u32_as_f32(r0w[wd] << Uint32(16))
                        r0_hi = u32_as_f32(r0w[wd] & Uint32(0xFFFF0000))
                        r1_lo = u32_as_f32(r1w[wd] << Uint32(16))
                        r1_hi = u32_as_f32(r1w[wd] & Uint32(0xFFFF0000))
                        r2_lo = u32_as_f32(r2w[wd] << Uint32(16))
                        r2_hi = u32_as_f32(r2w[wd] & Uint32(0xFFFF0000))
                        r3_lo = u32_as_f32(r3w[wd] << Uint32(16))
                        r3_hi = u32_as_f32(r3w[wd] & Uint32(0xFFFF0000))
                        o0w[wd] = _pack_bf16_pair(
                            p0 * xv_lo
                            + c_vals[0] * r0_lo
                            + c_vals[4] * r1_lo
                            + c_vals[8] * r2_lo
                            + c_vals[12] * r3_lo,
                            p0 * xv_hi
                            + c_vals[0] * r0_hi
                            + c_vals[4] * r1_hi
                            + c_vals[8] * r2_hi
                            + c_vals[12] * r3_hi,
                        )
                        o1w[wd] = _pack_bf16_pair(
                            p1 * xv_lo
                            + c_vals[1] * r0_lo
                            + c_vals[5] * r1_lo
                            + c_vals[9] * r2_lo
                            + c_vals[13] * r3_lo,
                            p1 * xv_hi
                            + c_vals[1] * r0_hi
                            + c_vals[5] * r1_hi
                            + c_vals[9] * r2_hi
                            + c_vals[13] * r3_hi,
                        )
                        o2w[wd] = _pack_bf16_pair(
                            p2 * xv_lo
                            + c_vals[2] * r0_lo
                            + c_vals[6] * r1_lo
                            + c_vals[10] * r2_lo
                            + c_vals[14] * r3_lo,
                            p2 * xv_hi
                            + c_vals[2] * r0_hi
                            + c_vals[6] * r1_hi
                            + c_vals[10] * r2_hi
                            + c_vals[14] * r3_hi,
                        )
                        o3w[wd] = _pack_bf16_pair(
                            p3 * xv_lo
                            + c_vals[3] * r0_lo
                            + c_vals[7] * r1_lo
                            + c_vals[11] * r2_lo
                            + c_vals[15] * r3_lo,
                            p3 * xv_hi
                            + c_vals[3] * r0_hi
                            + c_vals[7] * r1_hi
                            + c_vals[11] * r2_hi
                            + c_vals[15] * r3_hi,
                        )
                        q0_lo = u32_as_f32(o0w[wd] << Uint32(16))
                        q0_hi = u32_as_f32(o0w[wd] & Uint32(0xFFFF0000))
                        q1_lo = u32_as_f32(o1w[wd] << Uint32(16))
                        q1_hi = u32_as_f32(o1w[wd] & Uint32(0xFFFF0000))
                        q2_lo = u32_as_f32(o2w[wd] << Uint32(16))
                        q2_hi = u32_as_f32(o2w[wd] & Uint32(0xFFFF0000))
                        q3_lo = u32_as_f32(o3w[wd] << Uint32(16))
                        q3_hi = u32_as_f32(o3w[wd] & Uint32(0xFFFF0000))
                        local_sq += (
                            q0_lo * q0_lo
                            + q1_lo * q1_lo
                            + q2_lo * q2_lo
                            + q3_lo * q3_lo
                            + q0_hi * q0_hi
                            + q1_hi * q1_hi
                            + q2_hi * q2_hi
                            + q3_hi * q3_hi
                        )

                    _st_global_wb_v4_u32(
                        out_base + row_res_off, o0w[0], o0w[1], o0w[2], o0w[3]
                    )
                    _st_global_wb_v4_u32(
                        out_base + row_res_off + row_bytes,
                        o1w[0],
                        o1w[1],
                        o1w[2],
                        o1w[3],
                    )
                    _st_global_wb_v4_u32(
                        out_base + row_res_off + Int64(2) * row_bytes,
                        o2w[0],
                        o2w[1],
                        o2w[2],
                        o2w[3],
                    )
                    _st_global_wb_v4_u32(
                        out_base + row_res_off + Int64(3) * row_bytes,
                        o3w[0],
                        o3w[1],
                        o3w[2],
                        o3w[3],
                    )
                else:
                    for wd in cutlass.range_constexpr(4):
                        o0w[wd] = Uint32(0)
                        o1w[wd] = Uint32(0)
                        o2w[wd] = Uint32(0)
                        o3w[wd] = Uint32(0)

                a_row_ptr = abase + Uint32(
                    (localrow * Int32(136) + qcol * Int32(8)) * Int32(2)
                )
                st_shared_v4_u32(a_row_ptr, o0w[0], o0w[1], o0w[2], o0w[3])
                st_shared_v4_u32(a_row_ptr + Uint32(64), o1w[0], o1w[1], o1w[2], o1w[3])
                st_shared_v4_u32(
                    a_row_ptr + Uint32(128), o2w[0], o2w[1], o2w[2], o2w[3]
                )
                st_shared_v4_u32(
                    a_row_ptr + Uint32(192), o3w[0], o3w[1], o3w[2], o3w[3]
                )
                sq_r_acc += _warp_quad_allreduce_sum(local_sq)

            cute.arch.cp_async_wait_group(0)
            if const_expr(
                self.device_slot_selection and self.num_warps == 8 and step == 0
            ):
                # Enforce hardware scoreboard wait on every thread's [epoch] load
                # before CTA arrival so the final CTA cannot advance [epoch] early.
                generation = sync_threads_after_u32(generation)
                if warp == Int32(7) and lane == Int32(0):
                    plain_graph_epoch_arrive(
                        self_signal + Int64(_PLAIN_GRAPH_EPOCH_OFFSET),
                        self_signal + Int64(_PLAIN_GRAPH_ARRIVED_OFFSET),
                        Uint32(gdim_x) * Uint32(gdim_y),
                    )
            else:
                cute.arch.sync_threads()

            if const_expr(self.k_split_mma):
                if warp < Int32(6):
                    hi0, hi1, hi2, hi3 = Float32(0), Float32(0), Float32(0), Float32(0)
                    lo0, lo1, lo2, lo3 = Float32(0), Float32(0), Float32(0), Float32(0)
                    for kk in cutlass.range_constexpr(8):
                        k0 = (k_half * Int32(8) + Int32(kk)) * Int32(8) + sub
                        k1 = k0 + Int32(4)
                        a0 = f32_to_raw_bits(Float32(a[row0, k0]))
                        a1 = f32_to_raw_bits(Float32(a[row1, k0]))
                        a2 = f32_to_raw_bits(Float32(a[row0, k1]))
                        a3 = f32_to_raw_bits(Float32(a[row1, k1]))
                        b0 = Float32(b[mix, k0])
                        b1 = Float32(b[mix, k1])
                        h0, h1 = f32_to_tf32_bits(b0), f32_to_tf32_bits(b1)
                        hi0, hi1, hi2, hi3 = tf32_mma_m16n8k8_f32(
                            hi0, hi1, hi2, hi3, a0, a1, a2, a3, h0, h1
                        )
                        lo0, lo1, lo2, lo3 = tf32_mma_m16n8k8_f32(
                            lo0,
                            lo1,
                            lo2,
                            lo3,
                            a0,
                            a1,
                            a2,
                            a3,
                            _tf32_residual_bits(b0, h0),
                            _tf32_residual_bits(b1, h1),
                        )
                        if const_expr(kk % 4 == 3):
                            total[0] += hi0 + lo0
                            total[1] += hi1 + lo1
                            total[2] += hi2 + lo2
                            total[3] += hi3 + lo3
                            hi0, hi1, hi2, hi3 = (
                                Float32(0),
                                Float32(0),
                                Float32(0),
                                Float32(0),
                            )
                            lo0, lo1, lo2, lo3 = (
                                Float32(0),
                                Float32(0),
                                Float32(0),
                                Float32(0),
                            )
            else:
                if warp < Int32((self.tile_m // 16) * 3):
                    hi0, hi1, hi2, hi3 = Float32(0), Float32(0), Float32(0), Float32(0)
                    lo0, lo1, lo2, lo3 = Float32(0), Float32(0), Float32(0), Float32(0)
                    for kk in cutlass.range_constexpr(16):
                        k0 = Int32(kk) * Int32(8) + sub
                        k1 = k0 + Int32(4)
                        a0 = f32_to_raw_bits(Float32(a[row0, k0]))
                        a1 = f32_to_raw_bits(Float32(a[row1, k0]))
                        a2 = f32_to_raw_bits(Float32(a[row0, k1]))
                        a3 = f32_to_raw_bits(Float32(a[row1, k1]))
                        b0 = Float32(b[mix, k0])
                        b1 = Float32(b[mix, k1])
                        h0, h1 = f32_to_tf32_bits(b0), f32_to_tf32_bits(b1)
                        hi0, hi1, hi2, hi3 = tf32_mma_m16n8k8_f32(
                            hi0, hi1, hi2, hi3, a0, a1, a2, a3, h0, h1
                        )
                        lo0, lo1, lo2, lo3 = tf32_mma_m16n8k8_f32(
                            lo0,
                            lo1,
                            lo2,
                            lo3,
                            a0,
                            a1,
                            a2,
                            a3,
                            _tf32_residual_bits(b0, h0),
                            _tf32_residual_bits(b1, h1),
                        )
                        if const_expr(kk % 4 == 3):
                            total[0] += hi0 + lo0
                            total[1] += hi1 + lo1
                            total[2] += hi2 + lo2
                            total[3] += hi3 + lo3
                            hi0, hi1, hi2, hi3 = (
                                Float32(0),
                                Float32(0),
                                Float32(0),
                                Float32(0),
                            )
                            lo0, lo1, lo2, lo3 = (
                                Float32(0),
                                Float32(0),
                                Float32(0),
                                Float32(0),
                            )
            if const_expr(self.steps_per_split > 1):
                cute.arch.sync_threads()

        # Store partials in [tokens, 25, splits] layout (splits contiguous).
        if const_expr(self.k_split_mma):
            if warp >= Int32(3) and warp < Int32(6):
                n0 = n_grp * Int32(8) + sub * Int32(2)
                half_sum[row0, n0] = total[0]
                half_sum[row0, n0 + Int32(1)] = total[1]
                half_sum[row1, n0] = total[2]
                half_sum[row1, n0 + Int32(1)] = total[3]
            cute.arch.sync_threads()
            if warp < Int32(3):
                n0 = n_grp * Int32(8) + sub * Int32(2)
                g_row0 = tile * Int32(self.tile_m) + row0
                if g_row0 < tokens:
                    rbase0 = Int64(g_row0) * Int64(
                        NONLAGGED_AR_MHC_PARTIAL_COLS * self.splits
                    )
                    partials[
                        rbase0
                        + Int64(n0 + Int32(1)) * Int64(self.splits)
                        + Int64(split)
                    ] = total[0] + half_sum[row0, n0]
                    partials[
                        rbase0
                        + Int64(n0 + Int32(2)) * Int64(self.splits)
                        + Int64(split)
                    ] = total[1] + half_sum[row0, n0 + Int32(1)]
                g_row1 = tile * Int32(self.tile_m) + row1
                if g_row1 < tokens:
                    rbase1 = Int64(g_row1) * Int64(
                        NONLAGGED_AR_MHC_PARTIAL_COLS * self.splits
                    )
                    partials[
                        rbase1
                        + Int64(n0 + Int32(1)) * Int64(self.splits)
                        + Int64(split)
                    ] = total[2] + half_sum[row1, n0]
                    partials[
                        rbase1
                        + Int64(n0 + Int32(2)) * Int64(self.splits)
                        + Int64(split)
                    ] = total[3] + half_sum[row1, n0 + Int32(1)]
        else:
            if warp < Int32((self.tile_m // 16) * 3):
                n0 = n_grp * Int32(8) + sub * Int32(2)
                g_row0 = tile * Int32(self.tile_m) + row0
                if g_row0 < tokens:
                    rbase0 = Int64(g_row0) * Int64(
                        NONLAGGED_AR_MHC_PARTIAL_COLS * self.splits
                    )
                    partials[
                        rbase0
                        + Int64(n0 + Int32(1)) * Int64(self.splits)
                        + Int64(split)
                    ] = total[0]
                    partials[
                        rbase0
                        + Int64(n0 + Int32(2)) * Int64(self.splits)
                        + Int64(split)
                    ] = total[1]
                g_row1 = tile * Int32(self.tile_m) + row1
                if g_row1 < tokens:
                    rbase1 = Int64(g_row1) * Int64(
                        NONLAGGED_AR_MHC_PARTIAL_COLS * self.splits
                    )
                    partials[
                        rbase1
                        + Int64(n0 + Int32(1)) * Int64(self.splits)
                        + Int64(split)
                    ] = total[2]
                    partials[
                        rbase1
                        + Int64(n0 + Int32(2)) * Int64(self.splits)
                        + Int64(split)
                    ] = total[3]

        if warp < self.load_warps and (lane % 4) == 0:
            row = tile * Int32(self.tile_m) + warp * Int32(8) + (lane // 4)
            if row < tokens:
                rbase = Int64(row) * Int64(NONLAGGED_AR_MHC_PARTIAL_COLS * self.splits)
                partials[rbase + Int64(split)] = sq_r_acc

        if const_expr(self.device_slot_selection and self.num_warps != 8):
            generation = sync_threads_after_u32(generation)
            if tid == Int32(0):
                plain_graph_epoch_arrive(
                    self_signal + Int64(_PLAIN_GRAPH_EPOCH_OFFSET),
                    self_signal + Int64(_PLAIN_GRAPH_ARRIVED_OFFSET),
                    Uint32(gdim_x) * Uint32(gdim_y),
                )

        if const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


class NonLaggedGramFinalizeKernel:
    """Stage 2 PDL kernel: single Y-norm CTA and dedicated Sinkhorn CTA per token."""

    def __init__(
        self,
        hidden: int,
        splits: int,
        rms_eps: float,
        hc_eps: float,
        norm_eps: float,
        sinkhorn_iters: int,
        norm_is_bf16: bool,
        *,
        use_pdl: bool = True,
        release_dependents: bool = False,
    ):
        self.hidden = int(hidden)
        self.splits = int(splits)
        self.rms_eps = float(rms_eps)
        self.hc_eps = float(hc_eps)
        self.norm_eps = float(norm_eps)
        self.sinkhorn_iters = int(sinkhorn_iters)
        self.norm_is_bf16 = bool(norm_is_bf16)
        self.use_pdl = bool(use_pdl)
        self.release_dependents = bool(release_dependents)
        if self.hidden not in NONLAGGED_AR_MHC_HIDDEN_SIZES or self.hidden % 32 != 0:
            raise ValueError(
                f"hidden must be one of {sorted(NONLAGGED_AR_MHC_HIDDEN_SIZES)}, got {self.hidden}"
            )
        total_steps = self.hidden // 32
        if self.splits <= 0 or total_steps % self.splits != 0:
            raise ValueError(
                f"splits ({self.splits}) must divide hidden // 32 ({total_steps})"
            )
        if self.sinkhorn_iters < 1:
            raise ValueError(f"sinkhorn_iters must be >= 1, got {self.sinkhorn_iters}")
        self.packs = self.hidden // 8
        self.num_threads = max(128, ((self.packs + 31) // 32) * 32)
        self.num_warps = self.num_threads // 32

    @cute.jit
    def __call__(
        self,
        res_ptr: cute.Pointer,
        partials_ptr: cute.Pointer,
        scale_ptr: cute.Pointer,
        bias_ptr: cute.Pointer,
        norm_ptr: cute.Pointer,
        post_ptr: cute.Pointer,
        comb_ptr: cute.Pointer,
        y_ptr: cute.Pointer,
        tokens: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            res_ptr,
            partials_ptr,
            cute.make_tensor(scale_ptr, cute.make_layout((Int64(1) << Int64(16),))),
            cute.make_tensor(bias_ptr, cute.make_layout((Int64(1) << Int64(16),))),
            norm_ptr,
            cute.make_tensor(norm_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            cute.make_tensor(post_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            cute.make_tensor(comb_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            y_ptr,
        ).launch(
            grid=(2, tokens, 1),
            block=(self.num_threads, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl or self.release_dependents,
        )

    @cute.jit
    def _reduce_col(
        self, partials_base: Int64, row: Int32, col: Int32, lane: Int32
    ) -> Float32:
        col_base = partials_base + (
            Int64(row) * Int64(NONLAGGED_AR_MHC_PARTIAL_COLS) + Int64(col)
        ) * Int64(self.splits * 4)
        if const_expr(self.splits == 128):
            w = ld_global_v4_u32(col_base + Int64(lane) * Int64(16))
            v = (u32_as_f32(w[0]) + u32_as_f32(w[1])) + (
                u32_as_f32(w[2]) + u32_as_f32(w[3])
            )
            return _warp_allreduce_sum(v)
        elif const_expr(self.splits == 64):
            v = ld_global_f32(col_base + Int64(lane) * Int64(4)) + ld_global_f32(
                col_base + Int64(lane + Int32(32)) * Int64(4)
            )
            return _warp_allreduce_sum(v)
        elif const_expr(self.splits == 32):
            return _warp_allreduce_sum(ld_global_f32(col_base + Int64(lane) * Int64(4)))
        else:
            acc = Float32(0.0)
            sp = lane
            while sp < Int32(self.splits):
                acc += ld_global_f32(col_base + Int64(sp) * Int64(4))
                sp += Int32(32)
            return _warp_allreduce_sum(acc)

    @cute.kernel
    def kernel(
        self,
        res_ptr: cute.Pointer,
        partials_ptr: cute.Pointer,
        scale: cute.Tensor,
        bias: cute.Tensor,
        norm_ptr: cute.Pointer,
        norm_t: cute.Tensor,
        post_out: cute.Tensor,
        comb_out: cute.Tensor,
        y_ptr: cute.Pointer,
    ):
        c_idx, row, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        lane, warp = tid % 32, tid // 32
        smem = utils.SmemAllocator()
        s_red = smem.allocate_tensor(Float32, cute.make_layout((28,)), 16)
        s_pre = smem.allocate_tensor(Float32, cute.make_layout((8,)), 16)
        s_warp_sq = smem.allocate_tensor(Float32, cute.make_layout((32,)), 16)

        partials_base = Int64(partials_ptr.toint())
        row_bytes = Int64(self.hidden * 2)
        res_row = Int64(res_ptr.toint()) + Int64(row) * Int64(4) * row_bytes
        y_row = Int64(y_ptr.toint()) + Int64(row) * row_bytes
        norm_base = Int64(norm_ptr.toint())

        # Preload static weights before griddepcontrol_wait to hide launch/L2 latency under PDL.
        s0 = Float32(scale[0]) if warp == Int32(0) else Float32(0.0)
        s1 = Float32(scale[1]) if warp == Int32(0) else Float32(0.0)
        s2 = Float32(scale[2]) if warp == Int32(0) else Float32(0.0)
        b_pre = (
            Float32(bias[lane])
            if (warp == Int32(0) and lane < Int32(4))
            else Float32(0.0)
        )
        b_post = (
            Float32(bias[lane + Int32(4)])
            if (warp == Int32(0) and lane < Int32(4))
            else Float32(0.0)
        )
        b_comb = (
            Float32(bias[lane + Int32(8)])
            if (warp == Int32(0) and lane < Int32(16))
            else Float32(0.0)
        )

        w_reg = cute.make_rmem_tensor((8,), Float32)
        pack = tid
        boff = Int64(pack) * Int64(16)
        has_pack = c_idx == Int32(0) and tid < Int32(self.packs)
        if has_pack:
            if const_expr(self.norm_is_bf16):
                if (norm_base & Int64(15)) == Int64(0):
                    ww = ld_global_v4_u32(norm_base + boff)
                    for wd in cutlass.range_constexpr(4):
                        w_reg[wd * 2] = u32_as_f32(ww[wd] << Uint32(16))
                        w_reg[wd * 2 + 1] = u32_as_f32(ww[wd] & Uint32(0xFFFF0000))
                else:
                    col0 = Int64(pack) * Int64(8)
                    for elem in cutlass.range_constexpr(8):
                        w_reg[elem] = Float32(norm_t[col0 + Int64(elem)])
            else:
                if (norm_base & Int64(15)) == Int64(0):
                    fboff = Int64(pack) * Int64(32)
                    w0 = ld_global_v4_u32(norm_base + fboff)
                    w1 = ld_global_v4_u32(norm_base + fboff + Int64(16))
                    for wd in cutlass.range_constexpr(4):
                        w_reg[wd] = u32_as_f32(w0[wd])
                        w_reg[wd + 4] = u32_as_f32(w1[wd])
                else:
                    col0 = Int64(pack) * Int64(8)
                    for elem in cutlass.range_constexpr(8):
                        w_reg[elem] = Float32(norm_t[col0 + Int64(elem)])

        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        if c_idx == Int32(1):
            # Dedicated Sinkhorn CTA: reduces sq_r (0) + post (5..8) + comb (9..24).
            if warp == Int32(0):
                sv = self._reduce_col(partials_base, row, Int32(0), lane)
                if lane == Int32(0):
                    s_red[0] = sv
            col = Int32(5) + warp
            while col < Int32(25):
                sv = self._reduce_col(partials_base, row, col, lane)
                if lane == Int32(0):
                    s_red[col] = sv
                col += Int32(self.num_warps)
            cute.arch.sync_threads()
            if warp == Int32(0):
                sq_r = Float32(s_red[0])
                inv_rms = cute.math.rsqrt(
                    sq_r / Float32(4 * self.hidden) + Float32(self.rms_eps),
                    fastmath=True,
                )
                if lane < Int32(4):
                    post_out[Int64(row) * Int64(4) + Int64(lane)] = Float32(2.0) / (
                        Float32(1.0)
                        + cute.math.exp(
                            -(Float32(s_red[Int32(5) + lane]) * inv_rms * s1 + b_post),
                            fastmath=True,
                        )
                    )
                c_v = Float32(0.0)
                if lane < Int32(16):
                    c_v = Float32(s_red[Int32(9) + lane]) * inv_rms * s2 + b_comb
                rowmax = _warp_quad_allreduce_max(c_v)
                c_v = cute.math.exp(c_v - rowmax, fastmath=True)
                rowsum = _warp_quad_allreduce_sum(c_v)
                c_v = c_v * cute.arch.rcp_approx(rowsum) + Float32(self.hc_eps)
                colsum = _warp_column4_allreduce_sum(c_v) + Float32(self.hc_eps)
                c_v *= cute.arch.rcp_approx(colsum)
                for _ in cutlass.range_constexpr(self.sinkhorn_iters - 1):
                    rowsum = _warp_quad_allreduce_sum(c_v) + Float32(self.hc_eps)
                    c_v *= cute.arch.rcp_approx(rowsum)
                    colsum = _warp_column4_allreduce_sum(c_v) + Float32(self.hc_eps)
                    c_v *= cute.arch.rcp_approx(colsum)
                if lane < Int32(16):
                    comb_out[Int64(row) * Int64(16) + Int64(lane)] = c_v
        else:
            # Y-norm CTA: reduce the 5 cols (0..4) for pre, preload residual_out from L2,
            # contract in BF16, and reduce squared BF16 norm across the CTA without cancellation.
            if warp < Int32(5):
                sv = self._reduce_col(partials_base, row, warp, lane)
                if lane == Int32(0):
                    s_red[warp] = sv
            cute.arch.sync_threads()

            # Overlap L2 reads of residual_out with warp 0's pre computation.
            r0w = cute.make_rmem_tensor((4,), Uint32)
            r1w = cute.make_rmem_tensor((4,), Uint32)
            r2w = cute.make_rmem_tensor((4,), Uint32)
            r3w = cute.make_rmem_tensor((4,), Uint32)
            if tid < Int32(self.packs):
                t0 = ld_global_v4_u32(res_row + boff)
                t1 = ld_global_v4_u32(res_row + row_bytes + boff)
                t2 = ld_global_v4_u32(res_row + Int64(2) * row_bytes + boff)
                t3 = ld_global_v4_u32(res_row + Int64(3) * row_bytes + boff)
                for wd in cutlass.range_constexpr(4):
                    r0w[wd] = t0[wd]
                    r1w[wd] = t1[wd]
                    r2w[wd] = t2[wd]
                    r3w[wd] = t3[wd]

            if warp == Int32(0):
                sq_r = Float32(s_red[0])
                inv_rms = cute.math.rsqrt(
                    sq_r / Float32(4 * self.hidden) + Float32(self.rms_eps),
                    fastmath=True,
                )
                if lane < Int32(4):
                    s_pre[lane] = Float32(1.0) / (
                        Float32(1.0)
                        + cute.math.exp(
                            -(Float32(s_red[Int32(1) + lane]) * inv_rms * s0 + b_pre),
                            fastmath=True,
                        )
                    ) + Float32(self.hc_eps)
            cute.arch.sync_threads()

            yb_reg = cute.make_rmem_tensor((8,), Float32)
            local_sy2 = Float32(0.0)
            if tid < Int32(self.packs):
                pr0 = Float32(s_pre[0])
                pr1 = Float32(s_pre[1])
                pr2 = Float32(s_pre[2])
                pr3 = Float32(s_pre[3])
                for wd in cutlass.range_constexpr(4):
                    r0_lo = u32_as_f32(r0w[wd] << Uint32(16))
                    r0_hi = u32_as_f32(r0w[wd] & Uint32(0xFFFF0000))
                    r1_lo = u32_as_f32(r1w[wd] << Uint32(16))
                    r1_hi = u32_as_f32(r1w[wd] & Uint32(0xFFFF0000))
                    r2_lo = u32_as_f32(r2w[wd] << Uint32(16))
                    r2_hi = u32_as_f32(r2w[wd] & Uint32(0xFFFF0000))
                    r3_lo = u32_as_f32(r3w[wd] << Uint32(16))
                    r3_hi = u32_as_f32(r3w[wd] & Uint32(0xFFFF0000))
                    yb_lo = Float32(
                        _contract_four(
                            pr0, pr1, pr2, pr3, r0_lo, r1_lo, r2_lo, r3_lo
                        ).to(BFloat16)
                    )
                    yb_hi = Float32(
                        _contract_four(
                            pr0, pr1, pr2, pr3, r0_hi, r1_hi, r2_hi, r3_hi
                        ).to(BFloat16)
                    )
                    yb_reg[wd * 2] = yb_lo
                    yb_reg[wd * 2 + 1] = yb_hi
                    local_sy2 += yb_lo * yb_lo + yb_hi * yb_hi
            warp_sy2 = _warp_allreduce_sum(local_sy2)
            if lane == Int32(0):
                s_warp_sq[warp] = warp_sy2
            cute.arch.sync_threads()

            if warp == Int32(0):
                w_val = (
                    Float32(s_warp_sq[lane])
                    if lane < Int32(self.num_warps)
                    else Float32(0.0)
                )
                total_sy2 = _warp_allreduce_sum(w_val)
                if lane == Int32(0):
                    s_pre[4] = cute.math.rsqrt(
                        total_sy2 / Float32(self.hidden) + Float32(self.norm_eps),
                        fastmath=True,
                    )
            cute.arch.sync_threads()

            if tid < Int32(self.packs):
                inv_y = Float32(s_pre[4])
                outw = cute.make_rmem_tensor((4,), Uint32)
                for wd in cutlass.range_constexpr(4):
                    outw[wd] = _pack_bf16_pair(
                        yb_reg[wd * 2] * inv_y * w_reg[wd * 2],
                        yb_reg[wd * 2 + 1] * inv_y * w_reg[wd * 2 + 1],
                    )
                st_global_v4_u32(y_row + boff, outw[0], outw[1], outw[2], outw[3])

        if const_expr(self.release_dependents):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


@program_cache
def compile_nonlagged_allreduce_mhc(
    ordinal: int,
    hidden: int,
    world_size: int,
    rank: int,
    max_tokens: int,
    rms_eps: float,
    hc_eps: float,
    norm_eps: float,
    sinkhorn_iters: int,
    norm_dtype: torch.dtype,
    *,
    has_allreduce: bool = True,
    has_addend: bool = False,
    device_slot_selection: bool = True,
    slot_bias: int = 0,
    release_dependents: bool = False,
    available_sms: int | None = None,
):
    ordinal = int(ordinal)
    hidden = int(hidden)
    world_size = int(world_size)
    rank = int(rank)
    max_tokens = int(max_tokens)
    has_allreduce = bool(has_allreduce)
    rms_eps = float(rms_eps)
    hc_eps = float(hc_eps)
    norm_eps = float(norm_eps)
    sinkhorn_iters = int(sinkhorn_iters)
    _validate_nonlagged_ar_mhc_geometry(
        hidden,
        world_size,
        rank,
        has_allreduce=has_allreduce,
        max_tokens=max_tokens,
        norm_dtype=norm_dtype,
        sinkhorn_iters=sinkhorn_iters,
    )
    norm_is_bf16 = norm_dtype == torch.bfloat16
    norm_cute_dt = BFloat16 if norm_is_bf16 else Float32
    has_addend = bool(has_addend)
    device_slot_selection = bool(device_slot_selection) and has_allreduce
    slot_bias = int(slot_bias) & 1 if device_slot_selection else 0
    release_dependents = bool(release_dependents)

    sm_count = _available_sm_count(ordinal, available_sms=available_sms)
    if sm_count is None or sm_count < 36:
        raise ValueError(
            f"compile_nonlagged_allreduce_mhc requires at least 36 available SMs, got {sm_count}"
        )
    tile_m, splits = nonlagged_ar_mhc_tile_and_splits(max_tokens, hidden, sm_count)
    grid_m = (max_tokens + tile_m - 1) // tile_m
    if splits <= 0 or (has_allreduce and grid_m * splits > sm_count):
        raise ValueError(
            f"non-lagged fused mHC AllReduce grid ({grid_m}x{splits}={grid_m * splits} CTAs) "
            f"exceeds available SM budget ({sm_count})"
        )
    expected_device = torch.device("cuda", ordinal)

    fake_partial = (
        make_ptr(cutlass.Uint64, 16, cute.AddressSpace.gmem, assumed_align=8),
        make_ptr(cutlass.Uint64, 16, cute.AddressSpace.gmem, assumed_align=8),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
    )
    norm_align = 2 if norm_is_bf16 else 4
    fake_finalize = (
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(norm_cute_dt, 16, cute.AddressSpace.gmem, assumed_align=norm_align),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
    )

    with torch.cuda.device(ordinal):
        partial_kernel = AllReduceMhcNonLaggedPartialKernel(
            hidden=hidden,
            world_size=world_size,
            rank=rank,
            tile_m=tile_m,
            splits=splits,
            has_allreduce=has_allreduce,
            has_addend=has_addend,
            device_slot_selection=device_slot_selection,
            slot_bias=slot_bias,
            use_pdl=True,
        )
        partial_key = (
            hidden,
            world_size,
            rank,
            tile_m,
            splits,
            has_allreduce,
            has_addend,
            device_slot_selection,
            slot_bias,
        )
        raw_partial = b12x_compile(
            partial_kernel,
            *fake_partial,
            Int64(1),
            Int64(0),
            Int32(1),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "norm.mhc.nonlagged_ar_partial", 4, partial_key
            ),
        )

        finalize_kernel = NonLaggedGramFinalizeKernel(
            hidden=hidden,
            splits=splits,
            rms_eps=rms_eps,
            hc_eps=hc_eps,
            norm_eps=norm_eps,
            sinkhorn_iters=sinkhorn_iters,
            norm_is_bf16=norm_is_bf16,
            use_pdl=True,
            release_dependents=release_dependents,
        )
        finalize_key = (
            hidden,
            splits,
            rms_eps,
            hc_eps,
            norm_eps,
            sinkhorn_iters,
            "bf16" if norm_is_bf16 else "fp32",
            release_dependents,
        )
        raw_finalize = b12x_compile(
            finalize_kernel,
            *fake_finalize,
            Int32(1),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "norm.mhc.nonlagged_gram_finalize", 3, finalize_key
            ),
        )

    def run(
        peer_table_address: int,
        signal_table_address: int,
        x: torch.Tensor,
        residual: torch.Tensor,
        prev_post: torch.Tensor,
        prev_comb: torch.Tensor,
        fn: torch.Tensor,
        scale: torch.Tensor,
        bias: torch.Tensor,
        norm_weight: torch.Tensor,
        partials: torch.Tensor,
        out: torch.Tensor,
        post_out: torch.Tensor,
        comb_out: torch.Tensor,
        y: torch.Tensor,
        *,
        shard_packs: int,
        payload_ready_region_packs: int = 0,
        input_addend: torch.Tensor | None = None,
        stream=None,
    ):
        tokens = int(residual.shape[0])
        if tokens == 0:
            return
        if tokens > max_tokens:
            raise ValueError(
                f"compile_nonlagged_allreduce_mhc compiled for max_tokens={max_tokens}, got {tokens}"
            )
        if has_addend:
            if input_addend is None:
                raise ValueError(
                    "compile_nonlagged_allreduce_mhc with has_addend=True requires input_addend"
                )
        elif input_addend is not None:
            raise ValueError(
                "compile_nonlagged_allreduce_mhc with has_addend=False does not accept input_addend"
            )
        if has_allreduce and int(shard_packs) < tokens * (hidden // 8):
            raise ValueError(
                f"shard_packs ({shard_packs}) must cover payload packs ({tokens * (hidden // 8)})"
            )
        required_partials = tokens * NONLAGGED_AR_MHC_PARTIAL_COLS * splits
        add_t = input_addend if has_addend else x
        for name, tensor, expected_dtype, required_elems, required_align in (
            ("x", x, torch.bfloat16, tokens * hidden, 16),
            ("input_addend", add_t, torch.bfloat16, tokens * hidden, 16),
            ("residual", residual, torch.bfloat16, tokens * 4 * hidden, 16),
            ("prev_post", prev_post, torch.float32, tokens * 4, 4),
            ("prev_comb", prev_comb, torch.float32, tokens * 16, 4),
            ("fn", fn, torch.float32, 24 * 4 * hidden, 4),
            ("scale", scale, torch.float32, 3, 4),
            ("bias", bias, torch.float32, 24, 4),
            ("norm_weight", norm_weight, norm_dtype, hidden, norm_align),
            ("partials", partials, torch.float32, required_partials, 16),
            ("out", out, torch.bfloat16, tokens * 4 * hidden, 16),
            ("post_out", post_out, torch.float32, tokens * 4, 4),
            ("comb_out", comb_out, torch.float32, tokens * 16, 4),
            ("y", y, torch.bfloat16, tokens * hidden, 16),
        ):
            if (
                tensor.dtype != expected_dtype
                or not tensor.is_contiguous()
                or tensor.device != expected_device
            ):
                raise ValueError(
                    f"compile_nonlagged_allreduce_mhc requires contiguous {expected_dtype} "
                    f"{name} on {expected_device}, got dtype={tensor.dtype}, "
                    f"contiguous={tensor.is_contiguous()}, device={tensor.device}"
                )
            if tensor.numel() < required_elems:
                raise ValueError(
                    f"compile_nonlagged_allreduce_mhc requires {name} with at least "
                    f"{required_elems} elements, got {tensor.numel()}"
                )
            if tensor.data_ptr() % required_align != 0:
                raise ValueError(
                    f"compile_nonlagged_allreduce_mhc requires {required_align}-byte aligned "
                    f"{name} pointer (got 0x{tensor.data_ptr():x})"
                )
        if stream is not None and hasattr(stream, "device"):
            stream_device = torch.device(stream.device)
            if stream_device != expected_device:
                raise ValueError(
                    f"compile_nonlagged_allreduce_mhc compiled for {expected_device}, "
                    f"got stream on {stream_device}"
                )
        if has_allreduce:
            runtime_grid_m = (tokens + tile_m - 1) // tile_m
            runtime_sms = _available_sm_count(ordinal, stream=stream)
            if runtime_sms is not None and runtime_grid_m * splits > runtime_sms:
                raise ValueError(
                    f"non-lagged fused mHC AllReduce grid ({runtime_grid_m}x{splits}="
                    f"{runtime_grid_m * splits} CTAs) exceeds stream SM budget ({runtime_sms})"
                )
            record_min_compute_sms(runtime_grid_m * splits)
        peer_addr = int(peer_table_address) if has_allreduce else int(x.data_ptr())
        sig_addr = int(signal_table_address) if device_slot_selection else peer_addr
        stream_int = stream.cuda_stream if hasattr(stream, "cuda_stream") else stream
        with torch.cuda.device(ordinal):
            cu_stream = cuda_stream_from_int_or_current(stream_int)
            run_compiled(
                raw_partial,
                (
                    make_ptr(
                        cutlass.Uint64,
                        peer_addr,
                        cute.AddressSpace.gmem,
                        assumed_align=8,
                    ),
                    make_ptr(
                        cutlass.Uint64,
                        sig_addr,
                        cute.AddressSpace.gmem,
                        assumed_align=8,
                    ),
                    make_ptr(
                        BFloat16, x.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
                    ),
                    make_ptr(
                        BFloat16,
                        add_t.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    ),
                    make_ptr(
                        BFloat16,
                        residual.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    ),
                    make_ptr(
                        Float32,
                        prev_post.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=4,
                    ),
                    make_ptr(
                        Float32,
                        prev_comb.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=4,
                    ),
                    make_ptr(
                        Float32, fn.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
                    ),
                    make_ptr(
                        Float32,
                        partials.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    ),
                    make_ptr(
                        BFloat16,
                        out.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    ),
                    Int64(int(shard_packs)),
                    Int64(int(payload_ready_region_packs)),
                    Int32(tokens),
                    cu_stream,
                ),
            )
            run_compiled(
                raw_finalize,
                (
                    make_ptr(
                        BFloat16,
                        out.data_ptr(),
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
                        Float32,
                        scale.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=4,
                    ),
                    make_ptr(
                        Float32,
                        bias.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=4,
                    ),
                    make_ptr(
                        norm_cute_dt,
                        norm_weight.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=norm_align,
                    ),
                    make_ptr(
                        Float32,
                        post_out.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=4,
                    ),
                    make_ptr(
                        Float32,
                        comb_out.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=4,
                    ),
                    make_ptr(
                        BFloat16, y.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
                    ),
                    Int32(tokens),
                    cu_stream,
                ),
            )

    return attach_programs(run, raw_partial, raw_finalize)


__all__ = [
    "AllReduceMhcNonLaggedPartialKernel",
    "NONLAGGED_AR_MHC_HIDDEN_SIZES",
    "NONLAGGED_AR_MHC_MAX_TOKENS",
    "NONLAGGED_AR_MHC_PARTIAL_COLS",
    "NonLaggedGramFinalizeKernel",
    "compile_nonlagged_allreduce_mhc",
    "nonlagged_ar_mhc_partials_shape",
    "nonlagged_ar_mhc_tile_and_splits",
    "oneshot_channel_sentinel_params",
    "supports_nonlagged_allreduce_mhc",
]
