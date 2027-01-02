"""W4A16 top-k reduction compilation and launch bindings."""

from __future__ import annotations

from cutlass.cutlass_dsl import Int32
from b12x._lib.compiler import KernelCompileSpec
from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import compile as b12x_compile
import cuda.bindings.driver as cuda
from b12x._lib.utils.device import current_cuda_stream
import cutlass.cute as cute
import cutlass
from b12x._lib.utils.pointers import make_ptr
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.program_cache import register_program_cache
from dataclasses import replace
import torch
from b12x.moe._shared.kernels.w4a16.kernel.config import (
    _FP32_TOPK_WEIGHTS,
    _cutlass_element_dtype,
)
from b12x.moe._shared.kernels.w4a16.kernel.sum import (
    W4A16TopKSumKernel,
    _normalize_w4a16_topk_sum_output_dtype,
    _select_w4a16_topk_sum_vec8_tiles_h,
)
from b12x.moe._shared.kernels.w4a16.kernel.types import W4A16TopKSumCompileResult


def _w4a16_topk_sum_torch_output_dtype(dtype: torch.dtype) -> str:
    if dtype == torch.float32:
        return "fp32"
    if dtype == torch.bfloat16:
        return "bf16"
    if dtype == torch.float16:
        return "fp16"
    raise TypeError(f"unsupported W4A16 top-k sum output dtype {dtype}")


def _cutlass_topk_sum_output_dtype(output_dtype: str):
    if output_dtype == "fp32":
        return cutlass.Float32
    return _cutlass_element_dtype(output_dtype)


def _w4a16_topk_sum_output_assumed_align(
    *, full_rotation: bool, output_dtype: str
) -> int:
    return 2 if (full_rotation and output_dtype != "fp32") else 4


_SUM_CACHE: dict[tuple, W4A16TopKSumCompileResult] = {}

register_program_cache(_SUM_CACHE)


def compile_w4a16_topk_sum(
    *,
    m: int,
    topk: int,
    hidden_size: int,
    element_dtype: str = "bf16",
    full_rotation: bool = False,
    intermediate_hadamard: bool = False,
    num_experts: int = 0,
    route_num_experts: int = 0,
    route_ids_dtype: torch.dtype = torch.int32,
    use_expert_map: bool = False,
    broadcast_svh: bool = False,
    float32_output: bool = False,
    output_dtype: str | None = None,
    apply_topk_weights: bool | None = None,
    discard_input: bool = False,
    raw_routes: bool = False,
) -> W4A16TopKSumCompileResult:
    cutlass_dtype = _cutlass_element_dtype(element_dtype)
    if route_ids_dtype not in (torch.int32, torch.int64):
        raise TypeError("top-k route expert ids must be int32 or int64")
    if apply_topk_weights is None:
        apply_topk_weights = _FP32_TOPK_WEIGHTS and not full_rotation
    apply_topk_weights = bool(apply_topk_weights)
    discard_input = bool(discard_input)
    raw_routes = bool(raw_routes)
    if raw_routes and (not full_rotation or intermediate_hadamard):
        raise ValueError(
            "raw_routes top-k sum requires full_rotation=True and intermediate_hadamard=False"
        )
    route_cutlass_dtype = (
        cutlass.Int32 if route_ids_dtype == torch.int32 else cutlass.Int64
    )
    resolved_output_dtype = _normalize_w4a16_topk_sum_output_dtype(
        element_dtype=element_dtype,
        full_rotation=bool(full_rotation),
        float32_output=bool(float32_output),
        output_dtype=output_dtype,
    )
    resolved_float32_output = resolved_output_dtype == "fp32"
    vec8_tiles_h = _select_w4a16_topk_sum_vec8_tiles_h(
        m=m,
        topk=topk,
        hidden_size=hidden_size,
        full_rotation=full_rotation,
        float32_output=resolved_float32_output,
    )
    cache_key = (
        "w4a16_topk_sum",
        element_dtype,
        topk,
        hidden_size,
        bool(full_rotation),
        bool(intermediate_hadamard),
        None if full_rotation else int(num_experts),
        None if full_rotation else int(route_num_experts),
        str(route_ids_dtype),
        bool(use_expert_map),
        bool(broadcast_svh),
        resolved_float32_output,
        resolved_output_dtype,
        apply_topk_weights,
        vec8_tiles_h,
        discard_input,
        raw_routes,
    )
    cached = _SUM_CACHE.get(cache_key)
    if cached is not None:
        return attach_programs(
            replace(
                cached,
                num_experts=int(num_experts),
                route_num_experts=int(route_num_experts),
            ),
            cached,
        )

    fc2_fake = make_ptr(cutlass_dtype, 16, cute.AddressSpace.gmem, assumed_align=16)
    output_cutlass_dtype = _cutlass_topk_sum_output_dtype(resolved_output_dtype)
    output_assumed_align = _w4a16_topk_sum_output_assumed_align(
        full_rotation=full_rotation, output_dtype=resolved_output_dtype
    )
    output_fake = make_ptr(
        output_cutlass_dtype,
        output_assumed_align,
        cute.AddressSpace.gmem,
        assumed_align=output_assumed_align,
    )
    topk_weights_fake = make_ptr(
        cutlass.Float32, 4, cute.AddressSpace.gmem, assumed_align=4
    )
    route_ids_align = 4 if route_ids_dtype == torch.int32 else 8
    route_ids_fake = make_ptr(
        route_cutlass_dtype,
        route_ids_align,
        cute.AddressSpace.gmem,
        assumed_align=route_ids_align,
    )
    expert_map_fake = make_ptr(
        cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4
    )
    svh_fake = make_ptr(cutlass.Float16, 16, cute.AddressSpace.gmem, assumed_align=16)
    kernel = W4A16TopKSumKernel(
        topk=topk,
        hidden_size=hidden_size,
        element_dtype=element_dtype,
        full_rotation=full_rotation,
        intermediate_hadamard=intermediate_hadamard,
        num_experts=num_experts,
        route_num_experts=route_num_experts,
        use_expert_map=use_expert_map,
        broadcast_svh=broadcast_svh,
        float32_output=resolved_float32_output,
        output_dtype=resolved_output_dtype,
        apply_topk_weights=apply_topk_weights,
        vec8_tiles_h=vec8_tiles_h,
        discard_input=discard_input,
        raw_routes=raw_routes,
    )
    raise_if_kernel_resolution_frozen(
        "cute.compile", target=kernel, cache_key=cache_key
    )
    compiled = b12x_compile(
        kernel,
        fc2_fake,
        output_fake,
        topk_weights_fake,
        route_ids_fake,
        expert_map_fake,
        svh_fake,
        Int32(num_experts),
        Int32(route_num_experts),
        1,
        current_cuda_stream(),
        compile_spec=KernelCompileSpec.from_key(
            "moe.w4a16.topk_sum",
            15,
            cache_key,
        ),
    )
    result = W4A16TopKSumCompileResult(
        compiled=compiled,
        m=0,
        topk=topk,
        hidden_size=hidden_size,
        full_rotation=bool(full_rotation),
        intermediate_hadamard=bool(intermediate_hadamard),
        num_experts=int(num_experts),
        route_num_experts=int(route_num_experts),
        route_ids_dtype=route_ids_dtype,
        use_expert_map=bool(use_expert_map),
        broadcast_svh=bool(broadcast_svh),
        apply_topk_weights=apply_topk_weights,
        vec8_tiles_h=vec8_tiles_h,
        discard_input=discard_input,
        output_dtype=resolved_output_dtype,
        raw_routes=raw_routes,
        element_dtype=element_dtype,
    )
    attach_programs(result, compiled)
    _SUM_CACHE[cache_key] = result
    return result


def _w4a16_topk_sum_launch_flat(
    fc2_out: torch.Tensor,
    output: torch.Tensor,
    m: int,
    topk: int,
    hidden_size: int,
    element_dtype: str,
    stream_int: int,
    *,
    full_rotation: bool = False,
    intermediate_hadamard: bool = False,
    num_experts: int = 0,
    topk_weights: torch.Tensor | None = None,
    route_expert_ids: torch.Tensor | None = None,
    expert_map: torch.Tensor | None = None,
    svh_table: torch.Tensor | None = None,
    launcher: W4A16TopKSumCompileResult | None = None,
    allow_discard_input: bool = False,
    raw_routes: bool = False,
) -> None:
    if launcher is not None and launcher.discard_input and not allow_discard_input:
        raise ValueError(
            "prepared W4A16 top-k sum launcher discards fc2_out in L2; "
            "pass allow_discard_input=True only when fc2_out is dead scratch"
        )
    full_rotation = bool(full_rotation)
    intermediate_hadamard = bool(intermediate_hadamard)
    raw_routes = bool(raw_routes)
    if (
        launcher is not None
        and bool(getattr(launcher, "raw_routes", False)) != raw_routes
    ):
        raise ValueError("prepared W4A16 top-k sum raw_routes differs from its binding")
    if launcher is not None and getattr(launcher, "element_dtype", None) not in (
        None,
        element_dtype,
    ):
        raise ValueError(
            "prepared W4A16 top-k sum element_dtype differs from its binding: "
            f"planned={launcher.element_dtype!r}, bound={element_dtype!r}"
        )
    if route_expert_ids is None:
        raise ValueError("W4A16 top-k sum requires route_expert_ids")
    route_ids_dtype = route_expert_ids.dtype
    if launcher is not None and launcher.route_ids_dtype != route_ids_dtype:
        raise ValueError("prepared top-k sum route-ID dtype differs from its binding")
    route_num_experts = 0 if expert_map is None else int(expert_map.numel())
    broadcast_svh = (
        full_rotation and svh_table is not None and svh_table.numel() == hidden_size
    )
    if launcher is not None and launcher.broadcast_svh != broadcast_svh:
        raise ValueError(
            "prepared W4A16 output rotation layout differs from the bound table"
        )
    actual_output_dtype = _w4a16_topk_sum_torch_output_dtype(output.dtype)
    if launcher is not None:
        planned_output_dtype = getattr(launcher, "output_dtype", None) or (
            "fp32" if full_rotation else element_dtype
        )
        if planned_output_dtype != actual_output_dtype:
            raise ValueError(
                "prepared W4A16 top-k sum output dtype differs from the bound output: "
                f"planned={planned_output_dtype!r}, bound={actual_output_dtype!r}"
            )
    applies_weights = (
        bool(getattr(launcher, "apply_topk_weights", False))
        if launcher is not None
        else (_FP32_TOPK_WEIGHTS and not full_rotation)
    )
    if applies_weights and topk_weights is None:
        raise RuntimeError(
            "B12X_W4A16_FP32_TOPK_WEIGHTS: this top-k sum applies router weights "
            "but none were passed"
        )
    sum_kernel = launcher or compile_w4a16_topk_sum(
        m=m,
        topk=topk,
        hidden_size=hidden_size,
        element_dtype=element_dtype,
        full_rotation=full_rotation,
        intermediate_hadamard=intermediate_hadamard,
        num_experts=num_experts,
        route_num_experts=route_num_experts,
        route_ids_dtype=route_ids_dtype,
        use_expert_map=expert_map is not None,
        broadcast_svh=broadcast_svh,
        float32_output=(not full_rotation and output.dtype == torch.float32),
        output_dtype=actual_output_dtype,
        raw_routes=raw_routes,
    )
    dummy_addr = fc2_out.data_ptr()
    weights_addr = dummy_addr if topk_weights is None else topk_weights.data_ptr()
    route_ids_addr = (
        dummy_addr if route_expert_ids is None else route_expert_ids.data_ptr()
    )
    expert_map_addr = dummy_addr if expert_map is None else expert_map.data_ptr()
    svh_addr = dummy_addr if svh_table is None else svh_table.data_ptr()
    if full_rotation:
        if fc2_out.data_ptr() % 8 != 0:
            raise ValueError(
                f"full_rotation top-k sum requires 8-byte-aligned fc2_out, got {fc2_out.data_ptr():#x}"
            )
        if svh_table is not None and svh_table.data_ptr() % 8 != 0:
            raise ValueError(
                f"full_rotation top-k sum requires 8-byte-aligned svh_table, got {svh_table.data_ptr():#x}"
            )
    route_cutlass_dtype = (
        cutlass.Int32 if route_ids_dtype == torch.int32 else cutlass.Int64
    )
    route_align = 4 if route_ids_dtype == torch.int32 else 8
    sum_kernel.compiled(
        make_ptr(
            _cutlass_element_dtype(element_dtype),
            fc2_out.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
        make_ptr(
            _cutlass_topk_sum_output_dtype(actual_output_dtype),
            output.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=_w4a16_topk_sum_output_assumed_align(
                full_rotation=full_rotation, output_dtype=actual_output_dtype
            ),
        ),
        make_ptr(
            cutlass.Float32,
            weights_addr,
            cute.AddressSpace.gmem,
            assumed_align=4,
        ),
        make_ptr(
            route_cutlass_dtype,
            route_ids_addr,
            cute.AddressSpace.gmem,
            assumed_align=route_align,
        ),
        make_ptr(
            cutlass.Int32,
            expert_map_addr,
            cute.AddressSpace.gmem,
            assumed_align=4,
        ),
        make_ptr(
            cutlass.Float16,
            svh_addr,
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
        Int32(num_experts),
        Int32(route_num_experts),
        m,
        cuda.CUstream(stream_int),
    )


@torch.library.custom_op(
    "b12x::w4a16_topk_sum_launch",
    mutates_args=("output",),
)
def _w4a16_topk_sum_launch_op(
    fc2_out: torch.Tensor,
    output: torch.Tensor,
    route_expert_ids: torch.Tensor,
    num_experts: int,
    m: int,
    topk: int,
    hidden_size: int,
    element_dtype: str,
    stream_int: int,
) -> None:
    _w4a16_topk_sum_launch_flat(
        fc2_out=fc2_out,
        output=output,
        m=m,
        topk=topk,
        hidden_size=hidden_size,
        element_dtype=element_dtype,
        stream_int=stream_int,
        route_expert_ids=route_expert_ids,
        num_experts=num_experts,
    )


@_w4a16_topk_sum_launch_op.register_fake
def _w4a16_topk_sum_launch_fake(
    fc2_out: torch.Tensor,
    output: torch.Tensor,
    route_expert_ids: torch.Tensor,
    num_experts: int,
    m: int,
    topk: int,
    hidden_size: int,
    element_dtype: str,
    stream_int: int,
) -> None:
    return None
