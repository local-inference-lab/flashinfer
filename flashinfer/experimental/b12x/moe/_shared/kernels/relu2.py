"""ReLU2 wrappers for the activation-specialized fused MoE backends."""

from __future__ import annotations

from typing import Tuple

from b12x.moe._shared.kernels.activations import CLAMPED_RELU2
from b12x.moe._shared.kernels.dynamic.kernel import MoEDynamicKernelBackend
from b12x.moe._shared.kernels.micro.kernel import MoEMicroKernelBackend
from b12x.moe._shared.kernels.w4a8.weights import W4A8_DEFAULT_WEIGHT_PACK


class MoEMicroKernelRelu2(MoEMicroKernelBackend):
    def __init__(
        self,
        sf_vec_size: int,
        mma_tiler_mn: Tuple[int, int],
        output_tile_count_n: int,
        *,
        fast_math: bool = False,
        share_input_across_experts: bool = False,
        share_expert_scales: bool = False,
        single_token: bool = False,
        dynamic_down_scale: bool = False,
        a8_mx_mode: bool = False,
        scale_format: str = "e4m3_k16",
        e8m0_scale_layout: str = "packed",
        weight_layout: str = "modelopt",
        nrv2_rescale_scales: bool = False,
        _native_packed_m1: bool = False,
    ):
        super().__init__(
            sf_vec_size,
            mma_tiler_mn,
            output_tile_count_n,
            fast_math=fast_math,
            activation="relu2",
            share_input_across_experts=share_input_across_experts,
            share_expert_scales=share_expert_scales,
            single_token=single_token,
            dynamic_down_scale=dynamic_down_scale,
            a8_mx_mode=a8_mx_mode,
            scale_format=scale_format,
            e8m0_scale_layout=e8m0_scale_layout,
            weight_layout=weight_layout,
            nrv2_rescale_scales=nrv2_rescale_scales,
            _native_packed_m1=_native_packed_m1,
        )

    @classmethod
    def is_supported(
        cls,
        m: int,
        k: int,
        n: int,
        num_topk: int,
        weight_E: int,
    ) -> bool:
        return super().is_supported(m, k, n, num_topk, weight_E)


class MoEDynamicKernelRelu2(MoEDynamicKernelBackend):
    def __init__(
        self,
        sf_vec_size: int,
        mma_tiler_mn: Tuple[int, int],
        *,
        fast_math: bool = False,
        mma_warps: int | None = None,
        dynamic_down_scale: bool = False,
        share_input_across_experts: bool = False,
        prequantized_input: bool = False,
        deterministic_output: bool = False,
        raw_routes: bool = False,
        split_fc1_scales: bool = False,
        num_topk: int = 1,
        swap_ab: bool = False,
        separate_w13_halves: bool = False,
        quant_recipe: str = "nvfp4",
        nrv2: bool = False,
        nrv2_rescale_scales: bool = False,
        fp32_atomic_output: bool = False,
        w4a8_repacked: bool = False,
        w4a8_n64_repacked: bool = False,
        w4a8_n64_tail: bool = False,
        w4a8_weight_pack: str = W4A8_DEFAULT_WEIGHT_PACK,
        direct_routing: bool = False,
        external_route_plan: bool = False,
        work_source: str = "materialized_queue",
        materialize_intermediate: bool = False,
        mxfp6_fmt_a: str | None = None,
        mxfp6_fmt_b: str | None = None,
        csf_inline_scales: bool = False,
        csf_inline_phase2: bool = False,
        materialized_fc1_cta_budget: int = 2,
        split_phase_launch: int = 0,
        skip_zero_scatter: bool = False,
    ):
        super().__init__(
            sf_vec_size,
            mma_tiler_mn,
            fast_math=fast_math,
            mma_warps=mma_warps,
            activation="relu2",
            dynamic_down_scale=dynamic_down_scale,
            share_input_across_experts=share_input_across_experts,
            prequantized_input=prequantized_input,
            deterministic_output=deterministic_output,
            raw_routes=raw_routes,
            split_fc1_scales=split_fc1_scales,
            num_topk=num_topk,
            swap_ab=swap_ab,
            separate_w13_halves=separate_w13_halves,
            quant_recipe=quant_recipe,
            nrv2=nrv2,
            nrv2_rescale_scales=nrv2_rescale_scales,
            fp32_atomic_output=fp32_atomic_output,
            w4a8_repacked=w4a8_repacked,
            w4a8_n64_repacked=w4a8_n64_repacked,
            w4a8_n64_tail=w4a8_n64_tail,
            w4a8_weight_pack=w4a8_weight_pack,
            direct_routing=direct_routing,
            external_route_plan=external_route_plan,
            work_source=work_source,
            materialize_intermediate=materialize_intermediate,
            mxfp6_fmt_a=mxfp6_fmt_a,
            mxfp6_fmt_b=mxfp6_fmt_b,
            csf_inline_scales=csf_inline_scales,
            csf_inline_phase2=csf_inline_phase2,
            materialized_fc1_cta_budget=materialized_fc1_cta_budget,
            split_phase_launch=split_phase_launch,
            skip_zero_scatter=skip_zero_scatter,
        )


class MoEMicroKernelClampedRelu2(MoEMicroKernelBackend):
    def __init__(
        self,
        sf_vec_size: int,
        mma_tiler_mn: Tuple[int, int],
        output_tile_count_n: int,
        *,
        relu2_clamp_scale: float,
        fast_math: bool = False,
        share_input_across_experts: bool = False,
        share_expert_scales: bool = False,
        single_token: bool = False,
        dynamic_down_scale: bool = False,
        a8_mx_mode: bool = False,
        scale_format: str = "e4m3_k16",
        e8m0_scale_layout: str = "packed",
        weight_layout: str = "modelopt",
    ):
        super().__init__(
            sf_vec_size,
            mma_tiler_mn,
            output_tile_count_n,
            fast_math=fast_math,
            activation=CLAMPED_RELU2,
            relu2_clamp_scale=relu2_clamp_scale,
            share_input_across_experts=share_input_across_experts,
            share_expert_scales=share_expert_scales,
            single_token=single_token,
            dynamic_down_scale=dynamic_down_scale,
            a8_mx_mode=a8_mx_mode,
            scale_format=scale_format,
            e8m0_scale_layout=e8m0_scale_layout,
            weight_layout=weight_layout,
        )

    @classmethod
    def is_supported(
        cls,
        m: int,
        k: int,
        n: int,
        num_topk: int,
        weight_E: int,
    ) -> bool:
        return super().is_supported(m, k, n, num_topk, weight_E)


class MoEDynamicKernelClampedRelu2(MoEDynamicKernelBackend):
    def __init__(
        self,
        sf_vec_size: int,
        mma_tiler_mn: Tuple[int, int],
        *,
        relu2_clamp_scale: float,
        fast_math: bool = False,
        mma_warps: int | None = None,
        dynamic_down_scale: bool = False,
        share_input_across_experts: bool = False,
        prequantized_input: bool = False,
        deterministic_output: bool = False,
        raw_routes: bool = False,
        split_fc1_scales: bool = False,
        num_topk: int = 1,
        swap_ab: bool = False,
        separate_w13_halves: bool = False,
        quant_recipe: str = "nvfp4",
        fp32_atomic_output: bool = False,
        w4a8_repacked: bool = False,
        w4a8_n64_repacked: bool = False,
        w4a8_n64_tail: bool = False,
        w4a8_weight_pack: str = W4A8_DEFAULT_WEIGHT_PACK,
        direct_routing: bool = False,
        external_route_plan: bool = False,
        work_source: str = "materialized_queue",
        materialize_intermediate: bool = False,
        mxfp6_fmt_a: str | None = None,
        mxfp6_fmt_b: str | None = None,
        csf_inline_scales: bool = False,
        csf_inline_phase2: bool = False,
        materialized_fc1_cta_budget: int = 2,
        split_phase_launch: int = 0,
        skip_zero_scatter: bool = False,
    ):
        super().__init__(
            sf_vec_size,
            mma_tiler_mn,
            fast_math=fast_math,
            mma_warps=mma_warps,
            activation=CLAMPED_RELU2,
            relu2_clamp_scale=relu2_clamp_scale,
            dynamic_down_scale=dynamic_down_scale,
            share_input_across_experts=share_input_across_experts,
            prequantized_input=prequantized_input,
            deterministic_output=deterministic_output,
            raw_routes=raw_routes,
            split_fc1_scales=split_fc1_scales,
            num_topk=num_topk,
            swap_ab=swap_ab,
            separate_w13_halves=separate_w13_halves,
            quant_recipe=quant_recipe,
            fp32_atomic_output=fp32_atomic_output,
            w4a8_repacked=w4a8_repacked,
            w4a8_n64_repacked=w4a8_n64_repacked,
            w4a8_n64_tail=w4a8_n64_tail,
            w4a8_weight_pack=w4a8_weight_pack,
            direct_routing=direct_routing,
            external_route_plan=external_route_plan,
            work_source=work_source,
            materialize_intermediate=materialize_intermediate,
            mxfp6_fmt_a=mxfp6_fmt_a,
            mxfp6_fmt_b=mxfp6_fmt_b,
            csf_inline_scales=csf_inline_scales,
            csf_inline_phase2=csf_inline_phase2,
            materialized_fc1_cta_budget=materialized_fc1_cta_budget,
            split_phase_launch=split_phase_launch,
            skip_zero_scatter=skip_zero_scatter,
        )


__all__ = [
    "MoEDynamicKernelClampedRelu2",
    "MoEDynamicKernelRelu2",
    "MoEMicroKernelClampedRelu2",
    "MoEMicroKernelRelu2",
]
