"""CuTe DSL kernel for the 4-rank two-step neighbor-only split-buffer RoCE ring all-reduce.

One launch performs a complete all-reduce across a 4-rank closed ring over the
existing ABI-15 one-shot region layout (``send[2]``, ``recv[4][2]``,
``flag[4][2][rails]``, ``ctrl``) without CPU mailbox relays:

1. step 1 stage: copy ``input`` (or ``input + addend`` in FP32 rounded to
   ``dtype`` when ``has_addend != 0``) into ``send[slot1]`` where
   ``seq1 = epoch + 1`` and ``slot1 = seq1 & 1``;
2. step 1 doorbell: the last block arriving at ``stage1_counter`` writes
   ``nbytes`` and ``KIND_RING2_STEP1`` (5) to slot ``slot1`` and rings ``seq1``.
   The proxy writes the lower half ``[0, half)`` directly to one 1-hop neighbor
   (``p_lo1``) and the upper half ``[half, nbytes)`` directly to the other
   (``p_hi1``);
3. step 1 wait and partial reduction: block 0 spins on the two direct neighbors'
   stripe flags (``cw`` and ``ccw``) and wakes blocks ``1 .. gdim - 1`` through
   GPU-resident ``step1_ready`` so non-zero blocks do not poll host memory.
   Every block reduces its packs of ``lo`` with ``recv[p_lo1][slot1]`` and
   ``hi`` with ``recv[p_hi1][slot1]`` in canonical FP32 order (``x0 + x1``,
   ``x2 + x3``, ``x0 + x3``, ``x1 + x2``) and stores the rounded partial sums
   into ``send[slot2]`` where ``seq2 = epoch + 2`` and ``slot2 = seq2 & 1``;
4. step 2 doorbell: the last block arriving at ``stage2_counter`` writes
   ``nbytes`` and ``KIND_RING2_STEP2`` (6) to slot ``slot2`` and rings ``seq2``.
   The proxy swaps which neighbor receives ``lo`` and ``hi``;
5. step 2 wait and final reduction: block 0 spins on the two direct neighbors'
   stripe flags for ``seq2`` and wakes other blocks through ``step2_ready``.
   Every block combines ``send[slot2]`` with ``recv[p_lo2][slot2]`` (``lo``) and
   ``recv[p_hi2][slot2]`` (``hi``) in canonical FP32 order
   (``(x0 + x1) + (x2 + x3)`` and ``(x0 + x3) + (x1 + x2)``) and stores to
   ``output``;
6. epilogue: the last block arriving at ``tail_counter`` checks GPU-local
   ``poison_ptr`` and advances ``epoch_ptr`` to ``seq2``.

Multi-block launches (``grid_blocks = 4``) assume block 0 and blocks ``1..3``
co-reside on the GPU so block 0 can publish ``step1_ready`` and ``step2_ready``.
On timeout, block 0 records the error and sets ``poison_ptr`` before still
publishing the ready word so waiting blocks exit cleanly without hanging.
"""

from __future__ import annotations

from collections.abc import Callable

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64, Uint32, Uint64
import torch

from b12x._lib.compiler import KernelCompileSpec
from b12x._lib.compiler import compile as b12x_compile
from b12x._lib.compile_plan import attach_programs
from b12x._lib.program_cache import program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import (
    cuda_device_context,
    current_cuda_stream,
    require_min_compute_sms,
)
from b12x._lib.utils.pointers import make_ptr

from ._cute_intrinsics import (
    atomic_add_relaxed_gpu_u32,
    fence_sc_gpu,
    fence_sc_sys,
    ld_global_v4_u32,
    ld_relaxed_gpu_u64,
    ld_relaxed_sys_v4_u32,
    spin_until_eq_acquire_gpu_u64,
    spin_until_eq_acquire_sys_u64,
    st_global_v4_u32,
    st_release_gpu_u64,
    st_relaxed_sys_u32,
    st_relaxed_sys_u64,
)
from ._oneshot_cute import (
    PACK_BYTES,
    _DTYPE_NAMES,
    _RoceOneshotLaunch,
    _dummy,
    _process_key,
)

KIND_RING2_STEP1 = 5
KIND_RING2_STEP2 = 6
_PREPARED_LAUNCHERS: set[tuple[object, ...]] = set()


class RoceRing2AllReduceLaunch(_RoceOneshotLaunch):
    def __init__(
        self,
        dtype_name: str,
        world_size: int,
        rank: int,
        threads: int,
        slots: int,
        flag_stride: int,
        hca_count: int,
    ) -> None:
        """Bind one 4-rank closed-ring two-step specialization."""
        if int(world_size) != 4:
            raise ValueError(
                f"RoCE two-step ring all-reduce requires world_size=4, got {world_size}"
            )
        if not 0 <= int(rank) < 4:
            raise ValueError(
                f"RoCE two-step ring all-reduce requires rank in 0..3, got {rank}"
            )
        if int(slots) != 2:
            raise ValueError(
                f"RoCE two-step ring all-reduce requires slots=2, got {slots}"
            )
        super().__init__(
            dtype_name, world_size, rank, threads, slots, flag_stride, hca_count
        )
        even = (self._rank & 1) == 0
        self._cw = (self._rank + 1) & 3
        self._ccw = (self._rank + 3) & 3
        # Step 1 (step=0): even ranks send lo->cw, hi->ccw; odd ranks swap.
        self._p_lo1 = self._cw if even else self._ccw
        self._p_hi1 = self._ccw if even else self._cw
        # Step 2 (step=1): swap direct neighbors for lo and hi.
        self._p_lo2 = self._ccw if even else self._cw
        self._p_hi2 = self._cw if even else self._ccw
        # Canonical FP32 operand order:
        # Step 1: lower rank first (0+1, 2+3 on lo; 0+3, 1+2 on hi).
        self._step1_lo_local_first = self._rank < self._p_lo1
        self._step1_hi_local_first = self._rank < self._p_hi1
        # Step 2: (x0+x1)+(x2+x3) on lo; (x0+x3)+(x1+x2) on hi.
        self._step2_lo_local_first = self._rank in (0, 1)
        self._step2_hi_local_first = self._rank in (0, 3)

    @cute.jit
    def _add_and_store(self, dst_addr: Int64, a_words, b_words) -> None:
        """Add two 16-byte packs in float32 (a + b) and store rounded to ``dtype``."""
        accumulator = cute.make_rmem_tensor((self._pack_elems,), cutlass.Float32)
        self._accumulate_words(accumulator, a_words, True)
        self._accumulate_words(accumulator, b_words, False)
        self._store_accumulator(dst_addr, accumulator)

    @cute.jit
    def _ring_doorbell(
        self,
        ctrl_base: Int64,
        slot: Int64,
        seq: Uint64,
        nbytes: Int32,
        kind: cutlass.Constexpr[int],
        counter_ptr: Int64,
        tidx: Int32,
        gdim: Int32,
    ) -> None:
        """Publish per-slot metadata and ring ``ctrl[0] = seq`` from the last arriving block."""
        if tidx == Int32(0):
            last_stager = gdim == Int32(1)
            if gdim != Int32(1):
                fence_sc_sys()
                prior = atomic_add_relaxed_gpu_u32(counter_ptr, Uint32(1))
                last_stager = (prior + Uint32(1)) % Uint32(gdim) == Uint32(0)
            if last_stager:
                st_relaxed_sys_u32(
                    ctrl_base + Int64(0x0010) + slot * Int64(4), Uint32(nbytes)
                )
                st_relaxed_sys_u32(
                    ctrl_base + Int64(0x0018) + slot * Int64(4), Uint32(kind)
                )
                fence_sc_sys()
                st_relaxed_sys_u64(ctrl_base, seq)

    @cute.jit
    def _wait_neighbors(
        self,
        flag_base: Int64,
        slot: Int64,
        seq: Uint64,
        ctrl_base: Int64,
        poison_ptr: Int64,
        ready_ptr: Int64,
        spin_limit: Uint32,
        bidx: Int32,
        tidx: Int32,
        gdim: Int32,
    ) -> None:
        """Block 0 waits for ``cw`` and ``ccw`` flags in host memory, then wakes peer blocks in L2."""
        if bidx == Int32(0):
            if tidx < Int32(2 * self._hca_count):
                peer = Int32(self._cw)
                hca = tidx
                if tidx >= Int32(self._hca_count):
                    peer = Int32(self._ccw)
                    hca = tidx - Int32(self._hca_count)
                flag_addr = flag_base + (
                    (Int64(peer) * Int64(self._slots) + slot) * Int64(self._hca_count)
                    + Int64(hca)
                ) * Int64(self._flag_stride)
                timed_out = spin_until_eq_acquire_sys_u64(flag_addr, seq, spin_limit)
                if timed_out != Uint32(0):
                    st_relaxed_sys_u32(ctrl_base + Int64(0x0030), Uint32(peer))
                    st_relaxed_sys_u32(ctrl_base + Int64(0x0034), Uint32(hca))
                    st_relaxed_sys_u32(ctrl_base + Int64(0x0038), Uint32(0))
                    fence_sc_sys()
                    st_relaxed_sys_u64(ctrl_base + Int64(0x0008), seq)
                    st_release_gpu_u64(poison_ptr, seq)
            cute.arch.sync_threads()
            if gdim != Int32(1):
                if tidx == Int32(0):
                    # Unconditionally wake waiting blocks; they check poison_ptr
                    # immediately after observing ready_ptr == seq.
                    st_release_gpu_u64(ready_ptr, seq)
        else:
            if tidx == Int32(0):
                spin_until_eq_acquire_gpu_u64(ready_ptr, seq)
            cute.arch.sync_threads()

    @cute.jit
    def __call__(
        self,
        input_ptr: cute.Pointer,
        addend_ptr: cute.Pointer,
        output_ptr: cute.Pointer,
        has_addend: Int32,
        size_packs: Int32,
        nbytes: Int32,
        recv_base: Int64,
        flag_base: Int64,
        send_base: Int64,
        ctrl_base: Int64,
        slot_bytes: Int64,
        epoch_ptr: Int64,
        stage1_counter_ptr: Int64,
        stage2_counter_ptr: Int64,
        tail_counter_ptr: Int64,
        step1_ready_ptr: Int64,
        step2_ready_ptr: Int64,
        poison_ptr: Int64,
        spin_limit: Uint32,
        grid_x: Int32,
        stream: cuda.CUstream,
    ) -> None:
        """Host entry: launch the two-step ring all-reduce kernel."""
        self.kernel(
            input_ptr,
            addend_ptr,
            output_ptr,
            has_addend,
            size_packs,
            nbytes,
            recv_base,
            flag_base,
            send_base,
            ctrl_base,
            slot_bytes,
            epoch_ptr,
            stage1_counter_ptr,
            stage2_counter_ptr,
            tail_counter_ptr,
            step1_ready_ptr,
            step2_ready_ptr,
            poison_ptr,
            spin_limit,
        ).launch(
            grid=(grid_x, 1, 1),
            block=[self._threads, 1, 1],
            cluster=(1, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        input_ptr: cute.Pointer,
        addend_ptr: cute.Pointer,
        output_ptr: cute.Pointer,
        has_addend: Int32,
        size_packs: Int32,
        nbytes: Int32,
        recv_base: Int64,
        flag_base: Int64,
        send_base: Int64,
        ctrl_base: Int64,
        slot_bytes: Int64,
        epoch_ptr: Int64,
        stage1_counter_ptr: Int64,
        stage2_counter_ptr: Int64,
        tail_counter_ptr: Int64,
        step1_ready_ptr: Int64,
        step2_ready_ptr: Int64,
        poison_ptr: Int64,
        spin_limit: Uint32,
    ) -> None:
        """Device kernel: two direct-neighbor split-buffer steps and epoch advance."""
        tidx_raw, _, _ = cute.arch.thread_idx()
        bidx_raw, _, _ = cute.arch.block_idx()
        gdim_raw, _, _ = cute.arch.grid_dim()
        tidx = Int32(tidx_raw)
        bidx = Int32(bidx_raw)
        gdim = Int32(gdim_raw)

        input_base = Int64(input_ptr.toint())
        addend_base = Int64(addend_ptr.toint())
        output_base = Int64(output_ptr.toint())

        epoch = ld_relaxed_gpu_u64(epoch_ptr)
        seq1 = epoch + Uint64(1)
        seq2 = epoch + Uint64(2)
        slot1 = Int64(seq1 & Uint64(1))
        slot2 = Int64(seq2 & Uint64(1))
        send_slot1 = send_base + slot1 * slot_bytes
        send_slot2 = send_base + slot2 * slot_bytes
        half_packs = size_packs // Int32(2)

        index = bidx * Int32(self._threads) + tidx
        stride = gdim * Int32(self._threads)

        poisoned = ld_relaxed_gpu_u64(poison_ptr)
        if poisoned == Uint64(0):
            # Step 1a: stage input (or input + addend) into send[slot1].
            stage_index = index
            if has_addend != Int32(0):
                while stage_index < size_packs:
                    offset = Int64(stage_index) * Int64(PACK_BYTES)
                    in_words = ld_global_v4_u32(input_base + offset)
                    add_words = ld_global_v4_u32(addend_base + offset)
                    self._add_and_store(send_slot1 + offset, in_words, add_words)
                    stage_index += stride
            else:
                while stage_index < size_packs:
                    offset = Int64(stage_index) * Int64(PACK_BYTES)
                    words = ld_global_v4_u32(input_base + offset)
                    st_global_v4_u32(
                        send_slot1 + offset, words[0], words[1], words[2], words[3]
                    )
                    stage_index += stride
            cute.arch.sync_threads()

            # Step 1b: last arriving block rings KIND_RING2_STEP1.
            self._ring_doorbell(
                ctrl_base,
                slot1,
                seq1,
                nbytes,
                KIND_RING2_STEP1,
                stage1_counter_ptr,
                tidx,
                gdim,
            )

            # Step 1c: wait for direct neighbors' seq1 stripe flags.
            self._wait_neighbors(
                flag_base,
                slot1,
                seq1,
                ctrl_base,
                poison_ptr,
                step1_ready_ptr,
                spin_limit,
                bidx,
                tidx,
                gdim,
            )

            failed = ld_relaxed_gpu_u64(poison_ptr)
            if failed == Uint64(0):
                # Step 1d: canonical pairwise reduction of lo and hi into send[slot2].
                recv_lo1 = (
                    recv_base
                    + (Int64(self._p_lo1) * Int64(self._slots) + slot1) * slot_bytes
                )
                recv_hi1 = (
                    recv_base
                    + (Int64(self._p_hi1) * Int64(self._slots) + slot1) * slot_bytes
                )
                local_step1_base = input_base
                if has_addend != Int32(0):
                    local_step1_base = send_slot1
                reduce_index = index
                while reduce_index < size_packs:
                    offset = Int64(reduce_index) * Int64(PACK_BYTES)
                    local_words = ld_global_v4_u32(local_step1_base + offset)
                    if reduce_index < half_packs:
                        peer_words = ld_relaxed_sys_v4_u32(recv_lo1 + offset)
                        if cutlass.const_expr(self._step1_lo_local_first):
                            self._add_and_store(
                                send_slot2 + offset, local_words, peer_words
                            )
                        else:
                            self._add_and_store(
                                send_slot2 + offset, peer_words, local_words
                            )
                    else:
                        peer_words = ld_relaxed_sys_v4_u32(recv_hi1 + offset)
                        if cutlass.const_expr(self._step1_hi_local_first):
                            self._add_and_store(
                                send_slot2 + offset, local_words, peer_words
                            )
                        else:
                            self._add_and_store(
                                send_slot2 + offset, peer_words, local_words
                            )
                    reduce_index += stride
                cute.arch.sync_threads()

                # Step 2a: last arriving block rings KIND_RING2_STEP2.
                self._ring_doorbell(
                    ctrl_base,
                    slot2,
                    seq2,
                    nbytes,
                    KIND_RING2_STEP2,
                    stage2_counter_ptr,
                    tidx,
                    gdim,
                )

                # Step 2b: wait for direct neighbors' seq2 stripe flags.
                self._wait_neighbors(
                    flag_base,
                    slot2,
                    seq2,
                    ctrl_base,
                    poison_ptr,
                    step2_ready_ptr,
                    spin_limit,
                    bidx,
                    tidx,
                    gdim,
                )

                failed2 = ld_relaxed_gpu_u64(poison_ptr)
                if failed2 == Uint64(0):
                    # Step 2c: canonical final reduction into output.
                    recv_lo2 = (
                        recv_base
                        + (Int64(self._p_lo2) * Int64(self._slots) + slot2) * slot_bytes
                    )
                    recv_hi2 = (
                        recv_base
                        + (Int64(self._p_hi2) * Int64(self._slots) + slot2) * slot_bytes
                    )
                    out_index = index
                    while out_index < size_packs:
                        offset = Int64(out_index) * Int64(PACK_BYTES)
                        local_words = ld_global_v4_u32(send_slot2 + offset)
                        if out_index < half_packs:
                            peer_words = ld_relaxed_sys_v4_u32(recv_lo2 + offset)
                            if cutlass.const_expr(self._step2_lo_local_first):
                                self._add_and_store(
                                    output_base + offset, local_words, peer_words
                                )
                            else:
                                self._add_and_store(
                                    output_base + offset, peer_words, local_words
                                )
                        else:
                            peer_words = ld_relaxed_sys_v4_u32(recv_hi2 + offset)
                            if cutlass.const_expr(self._step2_hi_local_first):
                                self._add_and_store(
                                    output_base + offset, local_words, peer_words
                                )
                            else:
                                self._add_and_store(
                                    output_base + offset, peer_words, local_words
                                )
                        out_index += stride

            # Epilogue: tail barrier, check GPU-local poison_ptr, advance epoch to seq2.
            fence_sc_gpu()
            cute.arch.sync_threads()
            if tidx == Int32(0):
                last_finisher = gdim == Int32(1)
                if gdim != Int32(1):
                    prior = atomic_add_relaxed_gpu_u32(tail_counter_ptr, Uint32(1))
                    last_finisher = (prior + Uint32(1)) % Uint32(gdim) == Uint32(0)
                if last_finisher:
                    fence_sc_gpu()
                    if ld_relaxed_gpu_u64(poison_ptr) == Uint64(0):
                        st_release_gpu_u64(epoch_ptr, seq2)


def is_launcher_prepared(*key) -> bool:
    """Return whether this exact process-local two-step ring launcher is loaded."""
    return _process_key(*key) in _PREPARED_LAUNCHERS


@program_cache
def get_launcher(
    dtype_name: str | torch.dtype,
    world_size: int,
    rank: int,
    threads: int,
    slots: int,
    flag_stride: int,
    hca_count: int,
    device_index: int,
) -> Callable[..., None]:
    """Compile the two-step ring all-reduce launcher once and return it."""
    if isinstance(dtype_name, torch.dtype):
        try:
            dtype_name = _DTYPE_NAMES[dtype_name]
        except KeyError:
            raise ValueError(
                f"unsupported RoCE two-step ring dtype {dtype_name!r}"
            ) from None
    process_key = _process_key(
        dtype_name,
        world_size,
        rank,
        threads,
        slots,
        flag_stride,
        hca_count,
        device_index,
    )
    launch = RoceRing2AllReduceLaunch(
        dtype_name, world_size, rank, threads, slots, flag_stride, hca_count
    )
    cache_key = (
        str(dtype_name),
        int(world_size),
        int(rank),
        int(threads),
        int(slots),
        int(flag_stride),
        int(hca_count),
    )
    raise_if_kernel_resolution_frozen(
        "cute.compile", target=launch, cache_key=cache_key
    )
    with cuda_device_context(device_index):
        raw = b12x_compile(
            launch,
            _dummy(cutlass.Uint32, 16),
            _dummy(cutlass.Uint32, 16),
            _dummy(cutlass.Uint32, 16),
            0,
            2,
            32,
            16,
            16,
            16,
            16,
            4096,
            16,
            16,
            16,
            16,
            16,
            16,
            16,
            1,
            1,
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key("comm.roce.ring2", 2, cache_key),
        )

    def run(
        input_address: int,
        addend_address: int,
        output_address: int,
        has_addend: int,
        size_packs: int,
        nbytes: int,
        recv_base: int,
        flag_base: int,
        send_base: int,
        ctrl_base: int,
        slot_bytes: int,
        epoch_address: int,
        stage1_counter_address: int,
        stage2_counter_address: int,
        tail_counter_address: int,
        step1_ready_address: int,
        step2_ready_address: int,
        poison_address: int,
        spin_limit: int,
        grid_x: int,
    ) -> None:
        """Launch the compiled two-step ring kernel with runtime scalar arguments."""
        with cuda_device_context(device_index):
            launch_stream = current_cuda_stream()
            require_min_compute_sms(
                int(grid_x),
                device=device_index,
                stream=launch_stream,
                owner="RoCE ring2",
            )
            raw(
                make_ptr(
                    cutlass.Uint32,
                    input_address,
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    cutlass.Uint32,
                    addend_address,
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    cutlass.Uint32,
                    output_address,
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                int(has_addend),
                int(size_packs),
                int(nbytes),
                int(recv_base),
                int(flag_base),
                int(send_base),
                int(ctrl_base),
                int(slot_bytes),
                int(epoch_address),
                int(stage1_counter_address),
                int(stage2_counter_address),
                int(tail_counter_address),
                int(step1_ready_address),
                int(step2_ready_address),
                int(poison_address),
                int(spin_limit),
                int(grid_x),
                launch_stream,
            )

    _PREPARED_LAUNCHERS.add(process_key)
    return attach_programs(run, raw)


__all__ = [
    "KIND_RING2_STEP1",
    "KIND_RING2_STEP2",
    "PACK_BYTES",
    "RoceRing2AllReduceLaunch",
    "get_launcher",
    "is_launcher_prepared",
]
