"""W4A16 MoE top-k reduction kernels."""

from __future__ import annotations

from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import Int32
from cutlass.cutlass_dsl import Int64
from cutlass.cutlass_dsl import T
from cutlass.cutlass_dsl import Uint32
from cutlass.cutlass_dsl import Uint64
from cutlass.cutlass_dsl import dsl_user_op
import cuda.bindings.driver as cuda
import cutlass.cute as cute
import cutlass
from b12x.moe._shared.kernels.routing_ids import local_expert_id
from b12x.moe._shared.kernels.w4a16.kernel.config import (
    _TOPK_SUM_PREFILL_MIN_M,
    _TOPK_SUM_PREFILL_VEC8_TILES_H,
    _covering_count,
    _materialize_w4a16_topk_route_f32,
)
from b12x._lib.intrinsics.memory import (
    create_l2_evict_first_policy,
    get_ptr_as_int64,
    ld_global_l2_hint_v2_u32,
    ld_global_nc_v2_u32,
    ld_global_v2_u32,
    st_global_u32,
    st_global_v2_u32,
    st_global_v4_f32,
    st_global_v4_u32,
)
from b12x.comm.pcie._cute_intrinsics import (
    pack_f32x2_to_bf16x2,
    pack_f32x2_to_f16x2,
    unpack_bf16x2,
    unpack_f16x2,
)


@dsl_user_op
def _ld_global_v4_u32_l2hint(
    base_ptr: Int64, cache_policy: Uint64, *, loc=None, ip=None
):
    """Load 128 bits (4 x uint32) from global memory with an L2 cache policy."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [
            Int64(base_ptr).ir_value(loc=loc, ip=ip),
            Uint64(cache_policy).ir_value(loc=loc, ip=ip),
        ],
        "ld.global.L2::cache_hint.v4.u32 {$0, $1, $2, $3}, [$4], $5;",
        "=r,=r,=r,=r,l,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), result, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [1], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [2], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _discard_global_l2_128(base_ptr: Int64, *, loc=None, ip=None):
    """Discard a 128-byte-aligned global memory line in L2 without writeback."""
    llvm.inline_asm(
        None,
        [Int64(base_ptr).ir_value(loc=loc, ip=ip)],
        "discard.global.L2 [$0], 128;",
        "l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _w4a16_topk_sum_uses_vec8_fast_path(
    *,
    topk: int,
    hidden_size: int,
    full_rotation: bool = False,
    float32_output: bool = False,
) -> bool:
    return bool(
        not full_rotation
        and not float32_output
        and int(hidden_size) > 0
        and int(hidden_size) % 8 == 0
        and 0 < int(topk) <= 32
    )


def _select_w4a16_topk_sum_vec8_tiles_h(
    *,
    m: int,
    topk: int,
    hidden_size: int,
    full_rotation: bool = False,
    float32_output: bool = False,
) -> int | None:
    if (
        int(m) >= _TOPK_SUM_PREFILL_MIN_M
        and _w4a16_topk_sum_uses_vec8_fast_path(
            topk=topk,
            hidden_size=hidden_size,
            full_rotation=full_rotation,
            float32_output=float32_output,
        )
        and int(hidden_size) // 8 >= 256
    ):
        return _TOPK_SUM_PREFILL_VEC8_TILES_H
    return None


def _normalize_w4a16_topk_sum_output_dtype(
    *,
    element_dtype: str,
    full_rotation: bool,
    float32_output: bool,
    output_dtype: str | None,
) -> str:
    if output_dtype is None:
        return "fp32" if (full_rotation or float32_output) else element_dtype
    resolved = str(output_dtype).lower()
    if resolved not in {"fp32", "bf16", "fp16"}:
        raise ValueError(f"unsupported output_dtype {output_dtype!r}")
    if float32_output and resolved != "fp32":
        raise ValueError(
            f"float32_output=True conflicts with output_dtype={output_dtype!r}"
        )
    if not full_rotation and resolved not in {"fp32", element_dtype}:
        raise ValueError(
            f"non-rotation top-k sum output_dtype must be fp32 or {element_dtype!r}, "
            f"got {output_dtype!r}"
        )
    return resolved


class W4A16TopKSumKernel:
    def __init__(
        self,
        *,
        topk: int,
        hidden_size: int,
        element_dtype: str = "bf16",
        full_rotation: bool = False,
        intermediate_hadamard: bool = False,
        num_experts: int = 0,
        route_num_experts: int = 0,
        use_expert_map: bool = False,
        broadcast_svh: bool = False,
        float32_output: bool = False,
        output_dtype: str | None = None,
        apply_topk_weights: bool = False,
        vec8_tiles_h: int | None = None,
        discard_input: bool = False,
        raw_routes: bool = False,
    ):
        if element_dtype not in {"bf16", "fp16"}:
            raise ValueError(f"unsupported element_dtype {element_dtype!r}")
        if topk <= 0 or hidden_size <= 0:
            raise ValueError("topk and hidden_size must be positive")
        if apply_topk_weights and full_rotation:
            raise ValueError("full-rotation top-k sum already applies router weights")
        if raw_routes and (not full_rotation or intermediate_hadamard):
            raise ValueError(
                "raw_routes top-k sum requires full_rotation=True and intermediate_hadamard=False"
            )
        # Plain path: multiply each route by its FP32 router weight (FC2 then
        # stores unweighted outputs; see _FP32_TOPK_WEIGHTS).
        self.apply_topk_weights = bool(apply_topk_weights)
        self.raw_routes = bool(raw_routes)
        self.topk = int(topk)
        self.hidden_size = int(hidden_size)
        self.element_dtype = element_dtype
        self.is_fp16 = element_dtype == "fp16"
        self.full_rotation = bool(full_rotation)
        self.intermediate_hadamard = bool(intermediate_hadamard)
        self.num_experts = int(num_experts)
        self.route_num_experts = int(route_num_experts)
        self.use_expert_map = bool(use_expert_map)
        # svh_table holds a single row shared by every expert; index it with a
        # zero expert stride.
        self.broadcast_svh = bool(broadcast_svh)
        self.output_dtype = _normalize_w4a16_topk_sum_output_dtype(
            element_dtype=self.element_dtype,
            full_rotation=self.full_rotation,
            float32_output=bool(float32_output),
            output_dtype=output_dtype,
        )
        self.float32_output = self.output_dtype == "fp32"
        if self.use_expert_map:
            if self.route_num_experts <= 0:
                raise ValueError("expert-map top-k sum requires route_num_experts > 0")
            if self.num_experts <= 0:
                raise ValueError("expert-map top-k sum requires num_experts > 0")
        if self.full_rotation:
            if self.element_dtype != "fp16":
                raise ValueError("full-rotation top-k sum requires fp16 route values")
            if self.hidden_size % 128 != 0:
                raise ValueError(
                    "full-rotation top-k sum requires hidden_size % 128 == 0"
                )
            if self.num_experts <= 0:
                raise ValueError("full-rotation top-k sum requires num_experts > 0")
        if self.intermediate_hadamard:
            if not self.full_rotation:
                raise ValueError(
                    "intermediate-Hadamard top-k sum requires full rotation"
                )
            if self.hidden_size % 512 != 0:
                raise ValueError(
                    "intermediate-Hadamard top-k sum requires hidden_size % 512 == 0"
                )
        self.prefill_slab_warps = 4
        if self.full_rotation and not self.intermediate_hadamard:
            self.route_warps = min(self.topk, 8)
            self.cta_threads = self.route_warps * 32
        else:
            self.route_warps = 8
            self.cta_threads = 256
        self.vec8_fast_path = _w4a16_topk_sum_uses_vec8_fast_path(
            topk=self.topk,
            hidden_size=self.hidden_size,
            full_rotation=self.full_rotation,
            float32_output=self.float32_output,
        )
        packs = self.hidden_size // 8
        req_vec8_tiles_h: int | None = None
        if vec8_tiles_h is not None:
            if isinstance(vec8_tiles_h, bool) or int(vec8_tiles_h) <= 0:
                raise ValueError("vec8_tiles_h must be a positive integer")
            req_vec8_tiles_h = int(vec8_tiles_h)
            if self.vec8_fast_path and req_vec8_tiles_h > packs:
                raise ValueError(
                    f"vec8_tiles_h ({req_vec8_tiles_h}) cannot exceed vec8 packs ({packs})"
                )
        # Opt-in destructive L2 discard for dead ephemeral FC2 scratch rows.
        # Requiring hidden_size % 256 == 0 makes packs (= hidden_size // 8) a
        # multiple of 32 (512 B = 4 x 128 B). Rounding vec8_packs_per_tile up
        # to a multiple of 32 and launching warp-multiple vec8_threads keeps
        # 128 B cache lines disjoint across warps/CTAs and guarantees full-warp
        # convergence at sync_warp() in every iteration while preserving
        # vec8_tiles_h=2 prefill tiling for all hidden_size >= 2048.
        self.discard_input_l2 = bool(
            discard_input and self.vec8_fast_path and self.hidden_size % 256 == 0
        )
        if self.discard_input_l2:
            if req_vec8_tiles_h is not None:
                raw_ppt = (packs + req_vec8_tiles_h - 1) // req_vec8_tiles_h
                self.vec8_packs_per_tile = ((raw_ppt + 31) // 32) * 32
            else:
                self.vec8_packs_per_tile = 64 if packs >= 256 else 32
            self.vec8_tiles_h = (
                packs + self.vec8_packs_per_tile - 1
            ) // self.vec8_packs_per_tile
            self.vec8_threads = min(self.vec8_packs_per_tile, 256)
        else:
            self.vec8_tiles_h = (
                req_vec8_tiles_h
                if req_vec8_tiles_h is not None
                else (14 if packs >= 256 else 4 if packs >= 128 else 1)
            )
            self.vec8_packs_per_tile = (
                packs + self.vec8_tiles_h - 1
            ) // self.vec8_tiles_h
            self.vec8_threads = (
                64
                if self.vec8_packs_per_tile <= 64
                else 128
                if self.vec8_packs_per_tile <= 128
                else 256
            )

    @cute.jit
    def _unpack_pair(self, value: cutlass.Uint32):
        if cutlass.const_expr(self.is_fp16):
            return unpack_f16x2(value)
        return unpack_bf16x2(value)

    @cute.jit
    def _pack_pair(self, lo: cutlass.Float32, hi: cutlass.Float32):
        if cutlass.const_expr(self.is_fp16):
            return pack_f32x2_to_f16x2(lo, hi)
        return pack_f32x2_to_bf16x2(lo, hi)

    @cute.jit
    def _cast_elem(self, x: cutlass.Float32):
        if cutlass.const_expr(self.output_dtype == "fp32"):
            return x
        if cutlass.const_expr(self.output_dtype == "fp16"):
            return cutlass.Float16(x)
        return cutlass.BFloat16(x)

    @cute.jit
    def _pack_output_pair(self, lo: cutlass.Float32, hi: cutlass.Float32):
        if cutlass.const_expr(self.output_dtype == "fp16"):
            return pack_f32x2_to_f16x2(lo, hi)
        return pack_f32x2_to_bf16x2(lo, hi)

    @cute.jit
    def _store_quad_output(
        self,
        output_flat: cute.Tensor,
        out_base_addr: Int64,
        out_aligned8,
        out_base: Int64,
        v0: cutlass.Float32,
        v1: cutlass.Float32,
        v2: cutlass.Float32,
        v3: cutlass.Float32,
    ):
        if cutlass.const_expr(self.output_dtype == "fp32"):
            out_addr = out_base_addr + out_base * Int64(4)
            if (out_addr & Int64(15)) == Int64(0):
                st_global_v4_f32(out_addr, v0, v1, v2, v3)
            else:
                output_flat[out_base + Int64(0)] = v0
                output_flat[out_base + Int64(1)] = v1
                output_flat[out_base + Int64(2)] = v2
                output_flat[out_base + Int64(3)] = v3
        else:
            w0 = self._pack_output_pair(v0, v1)
            w1 = self._pack_output_pair(v2, v3)
            if out_aligned8:
                st_global_v2_u32(out_base_addr + out_base * Int64(2), w0, w1)
            else:
                output_flat[out_base + Int64(0)] = self._cast_elem(v0)
                output_flat[out_base + Int64(1)] = self._cast_elem(v1)
                output_flat[out_base + Int64(2)] = self._cast_elem(v2)
                output_flat[out_base + Int64(3)] = self._cast_elem(v3)

    @cute.jit
    def __call__(
        self,
        fc2_ptr: cute.Pointer,
        output_ptr: cute.Pointer,
        topk_weights_ptr: cute.Pointer,
        route_expert_ids_ptr: cute.Pointer,
        expert_map_ptr: cute.Pointer,
        svh_ptr: cute.Pointer,
        weight_num_experts: cutlass.Int32,
        route_num_experts: cutlass.Int32,
        active_m: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        fc2_flat = cute.make_tensor(
            fc2_ptr,
            layout=cute.make_layout(
                (active_m * Int32(self.topk * self.hidden_size),), stride=(1,)
            ),
        )
        output_elems = (
            active_m * Int32(self.topk * self.hidden_size)
            if cutlass.const_expr(self.raw_routes)
            else active_m * Int32(self.hidden_size)
        )
        output_flat = cute.make_tensor(
            output_ptr,
            layout=cute.make_layout((output_elems,), stride=(1,)),
        )
        topk_weights_flat = cute.make_tensor(
            topk_weights_ptr,
            layout=cute.make_layout((active_m * Int32(self.topk),), stride=(1,)),
        )
        route_expert_ids_flat = cute.make_tensor(
            route_expert_ids_ptr,
            layout=cute.make_layout((active_m * Int32(self.topk),), stride=(1,)),
        )
        expert_map_flat = cute.make_tensor(
            expert_map_ptr,
            layout=cute.make_layout(
                (Int64(route_num_experts) + Int64(1),), stride=(1,)
            ),
        )
        svh_rows = Int64(weight_num_experts)
        if cutlass.const_expr(self.broadcast_svh):
            svh_rows = Int64(1)
        svh_flat = cute.make_tensor(
            svh_ptr,
            layout=cute.make_layout((svh_rows * Int64(self.hidden_size),), stride=(1,)),
        )
        if cutlass.const_expr(self.full_rotation and not self.intermediate_hadamard):
            total = active_m * Int32(self.hidden_size // 128)
            if (
                not cutlass.const_expr(self.raw_routes)
                and active_m >= Int32(_TOPK_SUM_PREFILL_MIN_M)
            ):
                self.kernel_full_rotation_warp_per_slab(
                    fc2_flat,
                    output_flat,
                    topk_weights_flat,
                    route_expert_ids_flat,
                    expert_map_flat,
                    svh_flat,
                    weight_num_experts,
                    route_num_experts,
                    active_m,
                ).launch(
                    grid=(_covering_count(total, self.prefill_slab_warps), 1, 1),
                    block=[self.prefill_slab_warps * 32, 1, 1],
                    stream=stream,
                )
            else:
                self.kernel(
                    fc2_flat,
                    output_flat,
                    topk_weights_flat,
                    route_expert_ids_flat,
                    expert_map_flat,
                    svh_flat,
                    weight_num_experts,
                    route_num_experts,
                    active_m,
                ).launch(
                    grid=(total, 1, 1),
                    block=[self.cta_threads, 1, 1],
                    stream=stream,
                )
            return
        if cutlass.const_expr(self.full_rotation):
            total = active_m * Int32(self.hidden_size // 512)
            grid = (total, 1, 1)
        elif cutlass.const_expr(self.vec8_fast_path):
            grid = (active_m, self.vec8_tiles_h, 1)
        else:
            total = active_m * Int32(self.hidden_size)
            grid = (_covering_count(total, self.cta_threads), 1, 1)
        launch_threads = self.vec8_threads if self.vec8_fast_path else self.cta_threads
        self.kernel(
            fc2_flat,
            output_flat,
            topk_weights_flat,
            route_expert_ids_flat,
            expert_map_flat,
            svh_flat,
            weight_num_experts,
            route_num_experts,
            active_m,
        ).launch(
            grid=grid,
            block=[launch_threads, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel_full_rotation_warp_per_slab(
        self,
        fc2_flat: cute.Tensor,
        output_flat: cute.Tensor,
        topk_weights_flat: cute.Tensor,
        route_expert_ids_flat: cute.Tensor,
        expert_map_flat: cute.Tensor,
        svh_flat: cute.Tensor,
        weight_num_experts: cutlass.Int32,
        route_num_experts: cutlass.Int32,
        active_m: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        tid = Int32(tidx)
        lane = tid & Int32(31)
        warp = tid >> Int32(5)
        nblk = Int32(self.hidden_size // 128)
        total_units = active_m * nblk
        unit = Int32(bidx) * Int32(self.prefill_slab_warps) + warp
        if unit < total_units:
            fc2_base_addr = Int64(fc2_flat.iterator.toint())
            svh_base_addr = Int64(svh_flat.iterator.toint())
            out_base_addr = Int64(output_flat.iterator.toint())
            out_aligned8 = (out_base_addr & Int64(7)) == Int64(0)
            token = unit // nblk
            blk = unit - token * nblk
            col0 = blk * Int32(128) + lane * Int32(4)
            acc0 = cutlass.Float32(0.0)
            acc1 = cutlass.Float32(0.0)
            acc2 = cutlass.Float32(0.0)
            acc3 = cutlass.Float32(0.0)
            for route in cutlass.range_constexpr(self.topk):
                row = token * Int32(self.topk) + Int32(route)
                raw_expert = route_expert_ids_flat[row]
                if cutlass.const_expr(self.use_expert_map):
                    expert = Int32(-1)
                    mapped_src = local_expert_id(raw_expert, route_num_experts)
                    if mapped_src >= Int32(0):
                        expert = local_expert_id(
                            expert_map_flat[mapped_src], weight_num_experts
                        )
                else:
                    expert = local_expert_id(raw_expert, weight_num_experts)
                if expert >= Int32(0):
                    base = Int64(row) * Int64(self.hidden_size) + Int64(col0)
                    u0, u1 = ld_global_v2_u32(fc2_base_addr + base * Int64(2))
                    v0, v1 = unpack_f16x2(u0)
                    v2, v3 = unpack_f16x2(u1)
                    h0, h1, h2, h3 = self._had128_quad(v0, v1, v2, v3, lane)
                    if cutlass.const_expr(self.broadcast_svh):
                        sbase = Int64(col0)
                    else:
                        sbase = Int64(expert) * Int64(self.hidden_size) + Int64(col0)
                    su0, su1 = ld_global_v2_u32(svh_base_addr + sbase * Int64(2))
                    s0, s1 = unpack_f16x2(su0)
                    s2, s3 = unpack_f16x2(su1)
                    weight = topk_weights_flat[row].to(cutlass.Float32)
                    acc0 += (h0 * s0) * weight
                    acc1 += (h1 * s1) * weight
                    acc2 += (h2 * s2) * weight
                    acc3 += (h3 * s3) * weight
            out_base = Int64(token) * Int64(self.hidden_size) + Int64(col0)
            self._store_quad_output(
                output_flat,
                out_base_addr,
                out_aligned8,
                out_base,
                acc0,
                acc1,
                acc2,
                acc3,
            )

    @cute.kernel
    def kernel(
        self,
        fc2_flat: cute.Tensor,
        output_flat: cute.Tensor,
        topk_weights_flat: cute.Tensor,
        route_expert_ids_flat: cute.Tensor,
        expert_map_flat: cute.Tensor,
        svh_flat: cute.Tensor,
        weight_num_experts: cutlass.Int32,
        route_num_experts: cutlass.Int32,
        active_m: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, _ = cute.arch.block_idx()
        if cutlass.const_expr(self.intermediate_hadamard and self.broadcast_svh):
            # The output scale is shared by every expert.  Linearity therefore
            # permits route reduction before the ordinary H128 cancellation:
            #
            #   sum_r w_r * (H128(v_r) * s)
            #     = H128(sum_r w_r * v_r) * s.
            #
            # This applies the two H128 transforms once per output subblock
            # instead of applying the first transform once per routed expert.
            tid = Int32(tidx)
            lane = tid & Int32(31)
            warp = tid >> Int32(5)
            unit = Int32(bidx)
            nblk = Int32(self.hidden_size // 512)
            total_units = active_m * nblk
            if unit < total_units:
                token = unit // nblk
                blk = unit - token * nblk
                block_col = blk * Int32(512)
                reduced_ptr = cute.arch.alloc_smem(cutlass.Float32, 512)
                reduced = cute.make_tensor(reduced_ptr, cute.make_layout(512))

                if warp < Int32(4):
                    fc2_l2_policy = create_l2_evict_first_policy()
                    sub = warp
                    col0 = block_col + sub * Int32(128) + lane * Int32(4)
                    acc0 = cutlass.Float32(0.0)
                    acc1 = cutlass.Float32(0.0)
                    acc2 = cutlass.Float32(0.0)
                    acc3 = cutlass.Float32(0.0)
                    for route in cutlass.range_constexpr(self.topk):
                        row = token * Int32(self.topk) + Int32(route)
                        raw_expert = route_expert_ids_flat[row]
                        if cutlass.const_expr(self.use_expert_map):
                            expert = Int32(-1)
                            mapped_src = local_expert_id(raw_expert, route_num_experts)
                            if mapped_src >= Int32(0):
                                expert = local_expert_id(
                                    expert_map_flat[mapped_src], weight_num_experts
                                )
                        else:
                            expert = local_expert_id(raw_expert, weight_num_experts)
                        if expert >= Int32(0):
                            weight = topk_weights_flat[row].to(cutlass.Float32)
                            base = Int64(row) * Int64(self.hidden_size) + Int64(col0)
                            vw0, vw1 = ld_global_l2_hint_v2_u32(
                                get_ptr_as_int64(fc2_flat, base), fc2_l2_policy
                            )
                            v0, v1 = unpack_f16x2(vw0)
                            v2, v3 = unpack_f16x2(vw1)
                            acc0 += v0 * weight
                            acc1 += v1 * weight
                            acc2 += v2 * weight
                            acc3 += v3 * weight
                    acc0, acc1, acc2, acc3 = self._had128_quad(
                        acc0, acc1, acc2, acc3, lane
                    )
                    sw0, sw1 = ld_global_nc_v2_u32(
                        get_ptr_as_int64(svh_flat, Int64(col0))
                    )
                    s0, s1 = unpack_f16x2(sw0)
                    s2, s3 = unpack_f16x2(sw1)
                    acc0 *= s0
                    acc1 *= s1
                    acc2 *= s2
                    acc3 *= s3
                    acc0, acc1, acc2, acc3 = self._had128_quad(
                        acc0, acc1, acc2, acc3, lane
                    )
                    reduced_base = sub * Int32(128) + lane * Int32(4)
                    reduced[reduced_base + Int32(0)] = acc0
                    reduced[reduced_base + Int32(1)] = acc1
                    reduced[reduced_base + Int32(2)] = acc2
                    reduced[reduced_base + Int32(3)] = acc3
                cute.arch.sync_threads()

                if warp == Int32(0):
                    elem = lane * Int32(4)
                    for reg in cutlass.range_constexpr(4):
                        off = elem + Int32(reg)
                        o0, o1, o2, o3 = self._had4_normalized(
                            reduced[off + Int32(0)],
                            reduced[off + Int32(128)],
                            reduced[off + Int32(256)],
                            reduced[off + Int32(384)],
                        )
                        out_base = Int64(token) * Int64(self.hidden_size) + Int64(
                            block_col + off
                        )
                        output_flat[out_base + Int64(0)] = self._cast_elem(o0)
                        output_flat[out_base + Int64(128)] = self._cast_elem(o1)
                        output_flat[out_base + Int64(256)] = self._cast_elem(o2)
                        output_flat[out_base + Int64(384)] = self._cast_elem(o3)
            return
        if cutlass.const_expr(self.intermediate_hadamard):
            tid = Int32(tidx)
            lane = tid & Int32(31)
            warp = tid >> Int32(5)
            unit = Int32(bidx)
            nblk = Int32(self.hidden_size // 512)
            total_units = active_m * nblk
            if unit < total_units:
                token = unit // nblk
                blk = unit - token * nblk
                block_col = blk * Int32(512)
                route_values_ptr = cute.arch.alloc_smem(
                    cutlass.Float32, self.topk * 512
                )
                route_values = cute.make_tensor(
                    route_values_ptr, cute.make_layout(self.topk * 512)
                )
                route_weights_ptr = cute.arch.alloc_smem(cutlass.Float32, self.topk)
                route_weights = cute.make_tensor(
                    route_weights_ptr, cute.make_layout(self.topk)
                )

                # Each task is one (route, H128 subblock).  Eight warps cover
                # the 4*topk tasks while retaining the existing independent
                # warp-local H128 implementation.
                fc2_l2_policy = create_l2_evict_first_policy()
                h_i64 = Int64(self.hidden_size)
                for task_group in cutlass.range_constexpr(
                    (self.topk * 4 + self.route_warps - 1) // self.route_warps
                ):
                    task = warp + Int32(task_group * self.route_warps)
                    route = task >> Int32(2)
                    sub = task & Int32(3)
                    valid_route = Int32(0)
                    expert = Int32(-1)
                    row = token * Int32(self.topk) + route
                    if route < Int32(self.topk):
                        raw_expert = route_expert_ids_flat[row]
                        if cutlass.const_expr(self.use_expert_map):
                            expert = Int32(-1)
                            mapped_src = local_expert_id(raw_expert, route_num_experts)
                            if mapped_src >= Int32(0):
                                expert = local_expert_id(
                                    expert_map_flat[mapped_src], weight_num_experts
                                )
                        else:
                            expert = local_expert_id(raw_expert, weight_num_experts)
                        if expert >= Int32(0):
                            valid_route = Int32(1)

                    hs0 = cutlass.Float32(0.0)
                    hs1 = cutlass.Float32(0.0)
                    hs2 = cutlass.Float32(0.0)
                    hs3 = cutlass.Float32(0.0)
                    col0 = block_col + sub * Int32(128) + lane * Int32(4)
                    if valid_route != Int32(0):
                        base = Int64(row) * h_i64 + Int64(col0)
                        vw0, vw1 = ld_global_l2_hint_v2_u32(
                            get_ptr_as_int64(fc2_flat, base), fc2_l2_policy
                        )
                        v0, v1 = unpack_f16x2(vw0)
                        v2, v3 = unpack_f16x2(vw1)
                        if cutlass.const_expr(self.broadcast_svh):
                            sbase = Int64(col0)
                        else:
                            sbase = Int64(expert) * h_i64 + Int64(col0)
                        sw0, sw1 = ld_global_nc_v2_u32(
                            get_ptr_as_int64(svh_flat, sbase)
                        )
                        s0, s1 = unpack_f16x2(sw0)
                        s2, s3 = unpack_f16x2(sw1)
                        h0, h1, h2, h3 = self._had128_quad(v0, v1, v2, v3, lane)
                        hs0 = h0 * s0
                        hs1 = h1 * s1
                        hs2 = h2 * s2
                        hs3 = h3 * s3
                    value_base = route * Int32(512) + sub * Int32(128) + lane * Int32(4)
                    if route < Int32(self.topk):
                        route_values[value_base + Int32(0)] = hs0
                        route_values[value_base + Int32(1)] = hs1
                        route_values[value_base + Int32(2)] = hs2
                        route_values[value_base + Int32(3)] = hs3
                        if lane == Int32(0) and sub == Int32(0):
                            weight = cutlass.Float32(0.0)
                            if valid_route != Int32(0):
                                weight = topk_weights_flat[row].to(cutlass.Float32)
                            route_weights[route] = weight
                cute.arch.sync_threads()

                # Four warps reduce one H128 subblock each.  The first 512
                # shared values become the weighted, ordinary-unrotated H512
                # vector, ready for the exact intermediate-Hadamard residual transform.
                if warp < Int32(4):
                    sub = warp
                    acc0 = cutlass.Float32(0.0)
                    acc1 = cutlass.Float32(0.0)
                    acc2 = cutlass.Float32(0.0)
                    acc3 = cutlass.Float32(0.0)
                    for route in cutlass.range_constexpr(self.topk):
                        value_base = (
                            Int32(route * 512) + sub * Int32(128) + lane * Int32(4)
                        )
                        weight = route_weights[Int32(route)]
                        acc0 += route_values[value_base + Int32(0)] * weight
                        acc1 += route_values[value_base + Int32(1)] * weight
                        acc2 += route_values[value_base + Int32(2)] * weight
                        acc3 += route_values[value_base + Int32(3)] * weight
                    acc0, acc1, acc2, acc3 = self._had128_quad(
                        acc0, acc1, acc2, acc3, lane
                    )
                    reduced_base = sub * Int32(128) + lane * Int32(4)
                    route_values[reduced_base + Int32(0)] = acc0
                    route_values[reduced_base + Int32(1)] = acc1
                    route_values[reduced_base + Int32(2)] = acc2
                    route_values[reduced_base + Int32(3)] = acc3
                cute.arch.sync_threads()

                if warp == Int32(0):
                    elem = lane * Int32(4)
                    for reg in cutlass.range_constexpr(4):
                        off = elem + Int32(reg)
                        o0, o1, o2, o3 = self._had4_normalized(
                            route_values[off + Int32(0)],
                            route_values[off + Int32(128)],
                            route_values[off + Int32(256)],
                            route_values[off + Int32(384)],
                        )
                        out_base = Int64(token) * Int64(self.hidden_size) + Int64(
                            block_col + off
                        )
                        output_flat[out_base + Int64(0)] = self._cast_elem(o0)
                        output_flat[out_base + Int64(128)] = self._cast_elem(o1)
                        output_flat[out_base + Int64(256)] = self._cast_elem(o2)
                        output_flat[out_base + Int64(384)] = self._cast_elem(o3)
            return
        if cutlass.const_expr(self.full_rotation):
            tid = Int32(tidx)
            lane = tid & Int32(31)
            warp = tid >> Int32(5)
            nblk = Int32(self.hidden_size // 128)
            total_units = active_m * nblk
            fc2_base_addr = Int64(fc2_flat.iterator.toint())
            svh_base_addr = Int64(svh_flat.iterator.toint())
            out_base_addr = Int64(output_flat.iterator.toint())
            out_aligned8 = (out_base_addr & Int64(7)) == Int64(0)
            unit = Int32(bidx)
            if unit < total_units:
                token = unit // nblk
                blk = unit - token * nblk
                col0 = blk * Int32(128) + lane * Int32(4)
                fc2_l2_policy = create_l2_evict_first_policy()
                h_i64 = Int64(self.hidden_size)
                if cutlass.const_expr(self.raw_routes):
                    for route_group in cutlass.range_constexpr(
                        (self.topk + self.route_warps - 1) // self.route_warps
                    ):
                        route = warp + Int32(route_group * self.route_warps)
                        if route < Int32(self.topk):
                            valid_route = Int32(0)
                            expert = Int32(-1)
                            row = token * Int32(self.topk) + route
                            raw_expert = route_expert_ids_flat[row]
                            if cutlass.const_expr(self.use_expert_map):
                                mapped_src = local_expert_id(
                                    raw_expert, route_num_experts
                                )
                                if mapped_src >= Int32(0):
                                    expert = local_expert_id(
                                        expert_map_flat[mapped_src], weight_num_experts
                                    )
                            else:
                                expert = local_expert_id(raw_expert, weight_num_experts)
                            if expert >= Int32(0):
                                valid_route = Int32(1)
                            hs0 = cutlass.Float32(0.0)
                            hs1 = cutlass.Float32(0.0)
                            hs2 = cutlass.Float32(0.0)
                            hs3 = cutlass.Float32(0.0)
                            if valid_route != Int32(0):
                                base = Int64(row) * h_i64 + Int64(col0)
                                vw0, vw1 = ld_global_l2_hint_v2_u32(
                                    fc2_base_addr + base * Int64(2), fc2_l2_policy
                                )
                                v0, v1 = unpack_f16x2(vw0)
                                v2, v3 = unpack_f16x2(vw1)
                                if cutlass.const_expr(self.broadcast_svh):
                                    sbase = Int64(col0)
                                else:
                                    sbase = Int64(expert) * h_i64 + Int64(col0)
                                sw0, sw1 = ld_global_nc_v2_u32(
                                    svh_base_addr + sbase * Int64(2)
                                )
                                s0, s1 = unpack_f16x2(sw0)
                                s2, s3 = unpack_f16x2(sw1)
                                h0, h1, h2, h3 = self._had128_quad(v0, v1, v2, v3, lane)
                                hs0 = h0 * s0
                                hs1 = h1 * s1
                                hs2 = h2 * s2
                                hs3 = h3 * s3
                            out_base = Int64(row) * h_i64 + Int64(col0)
                            self._store_quad_output(
                                output_flat,
                                out_base_addr,
                                out_aligned8,
                                out_base,
                                hs0,
                                hs1,
                                hs2,
                                hs3,
                            )
                else:
                    route_values_ptr = cute.arch.alloc_smem(
                        cutlass.Float32, self.topk * 128
                    )
                    route_values = cute.make_tensor(
                        route_values_ptr, cute.make_layout(self.topk * 128)
                    )
                    route_weights_ptr = cute.arch.alloc_smem(cutlass.Float32, self.topk)
                    route_weights = cute.make_tensor(
                        route_weights_ptr, cute.make_layout(self.topk)
                    )
                    for route_group in cutlass.range_constexpr(
                        (self.topk + self.route_warps - 1) // self.route_warps
                    ):
                        route = warp + Int32(route_group * self.route_warps)
                        valid_route = Int32(0)
                        expert = Int32(-1)
                        row = token * Int32(self.topk) + route
                        if route < Int32(self.topk):
                            raw_expert = route_expert_ids_flat[row]
                            if cutlass.const_expr(self.use_expert_map):
                                expert = Int32(-1)
                                mapped_src = local_expert_id(raw_expert, route_num_experts)
                                if mapped_src >= Int32(0):
                                    expert = local_expert_id(
                                        expert_map_flat[mapped_src], weight_num_experts
                                    )
                            else:
                                expert = local_expert_id(raw_expert, weight_num_experts)
                            if expert >= Int32(0):
                                valid_route = Int32(1)

                        hs0 = cutlass.Float32(0.0)
                        hs1 = cutlass.Float32(0.0)
                        hs2 = cutlass.Float32(0.0)
                        hs3 = cutlass.Float32(0.0)
                        if valid_route != Int32(0):
                            base = Int64(row) * h_i64 + Int64(col0)
                            vw0, vw1 = ld_global_l2_hint_v2_u32(
                                fc2_base_addr + base * Int64(2), fc2_l2_policy
                            )
                            v0, v1 = unpack_f16x2(vw0)
                            v2, v3 = unpack_f16x2(vw1)
                            if cutlass.const_expr(self.broadcast_svh):
                                sbase = Int64(col0)
                            else:
                                sbase = Int64(expert) * h_i64 + Int64(col0)
                            sw0, sw1 = ld_global_nc_v2_u32(
                                svh_base_addr + sbase * Int64(2)
                            )
                            s0, s1 = unpack_f16x2(sw0)
                            s2, s3 = unpack_f16x2(sw1)
                            h0, h1, h2, h3 = self._had128_quad(v0, v1, v2, v3, lane)
                            hs0 = h0 * s0
                            hs1 = h1 * s1
                            hs2 = h2 * s2
                            hs3 = h3 * s3
                        value_base = route * Int32(128) + lane * Int32(4)
                        if route < Int32(self.topk):
                            route_values[value_base + Int32(0)] = hs0
                            route_values[value_base + Int32(1)] = hs1
                            route_values[value_base + Int32(2)] = hs2
                            route_values[value_base + Int32(3)] = hs3
                            if lane == Int32(0):
                                weight = cutlass.Float32(0.0)
                                if valid_route != Int32(0):
                                    weight = topk_weights_flat[row].to(cutlass.Float32)
                                route_weights[route] = weight
                    cute.arch.sync_threads()

                    if warp == Int32(0):
                        acc0 = cutlass.Float32(0.0)
                        acc1 = cutlass.Float32(0.0)
                        acc2 = cutlass.Float32(0.0)
                        acc3 = cutlass.Float32(0.0)
                        for route in cutlass.range_constexpr(self.topk):
                            value_base = Int32(route * 128) + lane * Int32(4)
                            weight = route_weights[Int32(route)]
                            acc0 += route_values[value_base + Int32(0)] * weight
                            acc1 += route_values[value_base + Int32(1)] * weight
                            acc2 += route_values[value_base + Int32(2)] * weight
                            acc3 += route_values[value_base + Int32(3)] * weight
                        out_base = Int64(token) * Int64(self.hidden_size) + Int64(col0)
                        self._store_quad_output(
                            output_flat,
                            out_base_addr,
                            out_aligned8,
                            out_base,
                            acc0,
                            acc1,
                            acc2,
                            acc3,
                        )
            return
        if cutlass.const_expr(self.vec8_fast_path):
            # One CTA per token: compact valid local-expert routes once into shared memory
            # in ascending route order (exact FP32 accumulation), then vectorize 128-bit loads/stores.
            tid = Int32(tidx)
            tok = Int32(bidx)
            smem = cutlass.utils.SmemAllocator()

            @cute.struct
            class RouteShm:
                active_rows: cute.struct.Align[cute.struct.MemRange[Int32, 32], 16]
                active_w: cute.struct.Align[
                    cute.struct.MemRange[cutlass.Float32, 32], 16
                ]
                count: cute.struct.Align[cute.struct.MemRange[Int32, 4], 16]

            st = smem.allocate(RouteShm)
            arows = st.active_rows.get_tensor(cute.make_layout((32,), stride=(1,)))
            aw = st.active_w.get_tensor(cute.make_layout((32,), stride=(1,)))
            cnt_t = st.count.get_tensor(cute.make_layout((4,), stride=(1,)))

            if tid == Int32(0):
                cnt = Int32(0)
                for route in cutlass.range_constexpr(self.topk):
                    row = tok * Int32(self.topk) + Int32(route)
                    valid_route = Int32(1)
                    raw_expert = route_expert_ids_flat[row]
                    if cutlass.const_expr(self.use_expert_map):
                        expert = Int32(-1)
                        mapped_src = local_expert_id(raw_expert, route_num_experts)
                        if mapped_src >= Int32(0):
                            expert = local_expert_id(
                                expert_map_flat[mapped_src], weight_num_experts
                            )
                        if expert < Int32(0):
                            valid_route = Int32(0)
                    elif raw_expert < 0:
                        valid_route = Int32(0)
                    elif weight_num_experts > Int32(0):
                        if raw_expert >= weight_num_experts:
                            valid_route = Int32(0)
                    if valid_route != Int32(0):
                        arows[cnt] = row
                        if cutlass.const_expr(self.apply_topk_weights):
                            aw[cnt] = topk_weights_flat[row].to(cutlass.Float32)
                        cnt += Int32(1)
                cnt_t[0] = cnt
            cute.arch.sync_threads()

            n_act = cnt_t[0]
            packs = Int32(self.hidden_size // 8)
            tile_start = Int32(bidy) * Int32(self.vec8_packs_per_tile)
            tile_end = cutlass.min(tile_start + Int32(self.vec8_packs_per_tile), packs)
            fc2_base_addr = Int64(fc2_flat.iterator.toint())
            out_base_addr = Int64(output_flat.iterator.toint())
            out_aligned16 = (out_base_addr & Int64(15)) == Int64(0)
            if cutlass.const_expr(self.discard_input_l2):
                fc2_bytes = Int64(active_m) * Int64(self.topk * self.hidden_size * 2)
                out_bytes = Int64(active_m) * Int64(self.hidden_size * 2)
                discard_ok = Int32(0)
                if out_base_addr < fc2_base_addr:
                    if fc2_base_addr - out_base_addr >= out_bytes:
                        discard_ok = Int32(1)
                elif fc2_base_addr < out_base_addr:
                    if out_base_addr - fc2_base_addr >= fc2_bytes:
                        discard_ok = Int32(1)
                if (fc2_base_addr & Int64(127)) != Int64(0):
                    discard_ok = Int32(0)
                if fc2_base_addr < Int64(0):
                    discard_ok = Int32(0)
                if out_base_addr < Int64(0):
                    discard_ok = Int32(0)
            fc2_l2_policy = create_l2_evict_first_policy()
            pack = tile_start + tid
            while pack < tile_end:
                acc = cute.make_rmem_tensor((8,), cutlass.Float32)
                for e in cutlass.range_constexpr(8):
                    acc[e] = cutlass.Float32(0.0)
                i = Int32(0)
                while i < n_act:
                    row = arows[i]
                    addr = fc2_base_addr + (
                        Int64(row) * Int64(packs) + Int64(pack)
                    ) * Int64(16)
                    words = _ld_global_v4_u32_l2hint(addr, fc2_l2_policy)
                    if cutlass.const_expr(self.apply_topk_weights):
                        wt = aw[i]
                        for p in cutlass.range_constexpr(4):
                            lo, hi = self._unpack_pair(words[p])
                            acc[p * 2] = (
                                acc[p * 2] + _materialize_w4a16_topk_route_f32(lo) * wt
                            )
                            acc[p * 2 + 1] = (
                                acc[p * 2 + 1]
                                + _materialize_w4a16_topk_route_f32(hi) * wt
                            )
                    else:
                        for p in cutlass.range_constexpr(4):
                            lo, hi = self._unpack_pair(words[p])
                            acc[p * 2] = acc[p * 2] + _materialize_w4a16_topk_route_f32(
                                lo
                            )
                            acc[p * 2 + 1] = acc[
                                p * 2 + 1
                            ] + _materialize_w4a16_topk_route_f32(hi)
                    i += Int32(1)
                w0 = self._pack_pair(acc[0], acc[1])
                w1 = self._pack_pair(acc[2], acc[3])
                w2 = self._pack_pair(acc[4], acc[5])
                w3 = self._pack_pair(acc[6], acc[7])
                out_addr = out_base_addr + (
                    Int64(tok) * Int64(packs) + Int64(pack)
                ) * Int64(16)
                if out_aligned16:
                    st_global_v4_u32(out_addr, w0, w1, w2, w3)
                else:
                    st_global_u32(out_addr, w0)
                    st_global_u32(out_addr + Int64(4), w1)
                    st_global_u32(out_addr + Int64(8), w2)
                    st_global_u32(out_addr + Int64(12), w3)
                if cutlass.const_expr(self.discard_input_l2):
                    # Store above depends on all loaded route words in every lane,
                    # ensuring all LDGs completed into registers before sync_warp().
                    cute.arch.sync_warp()
                    if discard_ok != Int32(0):
                        if (tid & Int32(7)) == Int32(0):
                            j = Int32(0)
                            while j < n_act:
                                d_row = arows[j]
                                d_addr = fc2_base_addr + (
                                    Int64(d_row) * Int64(packs) + Int64(pack)
                                ) * Int64(16)
                                _discard_global_l2_128(d_addr)
                                j += Int32(1)
                pack += Int32(self.vec8_threads)
            return
        idx = Int32(bidx) * Int32(self.cta_threads) + Int32(tidx)
        total = active_m * Int32(self.hidden_size)
        if idx < total:
            token = idx // Int32(self.hidden_size)
            col = idx - token * Int32(self.hidden_size)
            acc = cutlass.Float32(0.0)
            for route in cutlass.range_constexpr(self.topk):
                row = token * Int32(self.topk) + Int32(route)
                valid_route = Int32(1)
                raw_expert = route_expert_ids_flat[row]
                if cutlass.const_expr(self.use_expert_map):
                    expert = Int32(-1)
                    mapped_src = local_expert_id(raw_expert, route_num_experts)
                    if mapped_src >= Int32(0):
                        expert = local_expert_id(
                            expert_map_flat[mapped_src], weight_num_experts
                        )
                    if expert < Int32(0):
                        valid_route = Int32(0)
                elif raw_expert < 0:
                    valid_route = Int32(0)
                elif weight_num_experts > Int32(0):
                    if raw_expert >= weight_num_experts:
                        valid_route = Int32(0)
                if valid_route != Int32(0):
                    route_value = fc2_flat[
                        Int64(row) * Int64(self.hidden_size) + Int64(col)
                    ].to(cutlass.Float32)
                    if cutlass.const_expr(self.apply_topk_weights):
                        acc += _materialize_w4a16_topk_route_f32(
                            route_value
                        ) * topk_weights_flat[row].to(cutlass.Float32)
                    else:
                        acc += _materialize_w4a16_topk_route_f32(route_value)
            output_flat[idx] = self._cast_elem(acc)

    @cute.jit
    def _had128_quad(
        self,
        v0: cutlass.Float32,
        v1: cutlass.Float32,
        v2: cutlass.Float32,
        v3: cutlass.Float32,
        lane: Int32,
    ):
        s0 = v0 + v1
        d0 = v0 - v1
        s1 = v2 + v3
        d1 = v2 - v3
        h0 = s0 + s1
        h1 = d0 + d1
        h2 = s0 - s1
        h3 = d0 - d1
        for i in cutlass.range_constexpr(5):
            st = 1 << i
            p0 = cute.arch.shuffle_sync_bfly(h0, offset=st)
            p1 = cute.arch.shuffle_sync_bfly(h1, offset=st)
            p2 = cute.arch.shuffle_sync_bfly(h2, offset=st)
            p3 = cute.arch.shuffle_sync_bfly(h3, offset=st)
            if (lane & Int32(st)) != Int32(0):
                h0 = p0 - h0
                h1 = p1 - h1
                h2 = p2 - h2
                h3 = p3 - h3
            else:
                h0 = p0 + h0
                h1 = p1 + h1
                h2 = p2 + h2
                h3 = p3 + h3
        rs = cutlass.Float32(0.088388347648)
        return h0 * rs, h1 * rs, h2 * rs, h3 * rs

    @cute.jit
    def _had4_normalized(
        self,
        v0: cutlass.Float32,
        v1: cutlass.Float32,
        v2: cutlass.Float32,
        v3: cutlass.Float32,
    ):
        s0 = v0 + v1
        d0 = v0 - v1
        s1 = v2 + v3
        d1 = v2 - v3
        rs = cutlass.Float32(0.5)
        return (
            (s0 + s1) * rs,
            (d0 + d1) * rs,
            (s0 - s1) * rs,
            (d0 - d1) * rs,
        )
