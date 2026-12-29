# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""100% Pure-CuTeDSL SM120 BVT v3.2 Routed MoE Runtime (Zero .cu/.so/ctypes).

Supports:
  - Rates 0..7 (BVT v3.1 bit-identical: 1.75..4.00_RAW, sfb=127)
  - Rate 8 (BVT v3.2 R400_DUAL2: 2x R200 W_hi + 0.25*W_lo, sfb=127/125, 0 extra scale bytes)
  - Native 3-stage persistent decode (prepacked_input=True skips PrepA; route_out_fp16=True skips H512!)
  - Standalone & Prefill (M up to 8192 chunking, adaptive M64/M128 warp-specialized!)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import cutlass
import cutlass.cute as cute
import torch
from cutlass.base_dsl.compiler import OptLevel
from cutlass.cute.runtime import make_ptr
from cutlass.cutlass_dsl import Int32

from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile
from b12x._lib.program_cache import program_cache
from b12x._lib.scratch import scratch_buffer_spec
from b12x._lib.utils.device import current_cuda_stream, get_visible_sm_count
from b12x.moe._shared.p8.bvt32.kernels_decode import (
    Bvt32DecW1FusedSiluKernel,
    Bvt32DecW1N8FusedSiluKernel,
    Bvt32DecW2FusedH128Kernel,
    Bvt32M16W1Fused8WarpKernel,
    Bvt32M16W1FusedKernel,
    Bvt32M16W2Kernel,
    Bvt32PrepAMxfp8Kernel,
    Bvt32ReduceTopkKernel,
    Bvt32RouteGroupKernel,
)
from b12x.moe._shared.p8.bvt32.kernels_prefill import (
    Bvt32WsFc1M128SiluKernel,
    Bvt32WsFc2M128Kernel,
)

BVT32_COMPILE_VERSION = 7
BVT32_ARENA_ALIGNMENT = 256
BVT32_PREFILL_CHUNK_TOKENS = 8192
BVT32_PROGRAM_FACTORY = __name__ + ":compile_bvt32_programs"


def _align_up(n: int, align: int = BVT32_ARENA_ALIGNMENT) -> int:
    return (int(n) + align - 1) & ~(align - 1)


def _fake_ptrs(n: int):
    return tuple(
        make_ptr(cutlass.Uint8, 16, cute.AddressSpace.gmem, assumed_align=16)
        for _ in range(n)
    )


def _ptr(t: torch.Tensor):
    return make_ptr(
        cutlass.Uint8, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
    )


@dataclass(frozen=True)
class Bvt32ProgramSpec:
    experts: int
    hidden: int
    intermediate: int
    topk: int
    n_sms: int = 188
    apply_h128_in: bool = True
    apply_h128_mid: bool = True
    use_pdl: bool = True
    is_v9_e2m1: bool = True
    is_bvt32: bool = True
    mac_override: int | None = None
    grouped_tile_m: int = 64
    csf_inline_scales: bool = False
    rp2_stride: int = 0
    direct_tokens: int = 128


@dataclass(frozen=True)
class Bvt32CompiledPrograms:
    prep_a: object
    route_grp_16: object
    route_grp_128: object
    dec_w1: object
    dec_w1_n8: object
    dec_w2_64: object
    dec_w2_32: object
    m16_w1: object
    m16_w1_4w: object
    m16_w2: object
    ws_fc1: object
    ws_fc2: object
    reduce_topk: object
    reduce_topk_accum: object


@program_cache
def _compile_bvt32_bundle(
    experts: int,
    hidden: int,
    intermediate: int,
    topk: int,
    n_sms: int,
    apply_h128_in: bool,
    apply_h128_mid: bool,
    use_pdl: bool,
    need_prefill: bool,
    ordinal: int = 0,
) -> Bvt32CompiledPrograms:
    dev_idx = int(ordinal)
    with torch.cuda.device(dev_idx):
        stream = current_cuda_stream()
        key_base = (
            experts,
            hidden,
            intermediate,
            topk,
            n_sms,
            apply_h128_in,
            apply_h128_mid,
            use_pdl,
        )

        def _c(name: str, kern, n_ptrs: int, n_i32: int = 0):
            max_regs = getattr(kern, "max_rregcount", None)
            opt = (
                f"--opt-level 3 --ptxas-options=--maxrregcount={int(max_regs)}"
                if max_regs is not None
                else "--opt-level 3"
            )
            args = (
                _fake_ptrs(n_ptrs) + tuple(Int32(0) for _ in range(n_i32)) + (stream,)
            )
            return b12x_compile(
                kern,
                *args,
                options=opt,
                compile_spec=KernelCompileSpec.from_key(
                    f"bvt32.{name}", BVT32_COMPILE_VERSION, key_base
                ),
            )

        prep_a = _c(
            "prep_a",
            Bvt32PrepAMxfp8Kernel(
                hidden=hidden, apply_h128=apply_h128_in, use_pdl=use_pdl
            ),
            3,
            1,
        )
        route_grp_16 = _c(
            "route_grp_16",
            Bvt32RouteGroupKernel(
                experts=experts,
                topk=topk,
                hidden=hidden,
                tile_m_shift=4,
                zero_invalid_routes=True,
                route_is_fp16=True,
                use_pdl=use_pdl,
            ),
            9,
            1,
        )
        dec_w1 = _c(
            "dec_w1",
            Bvt32DecW1FusedSiluKernel(
                experts=experts,
                topk=topk,
                hidden=hidden,
                inter=intermediate,
                use_pdl=use_pdl,
            ),
            8,
            1,
        )
        dec_w1_n8 = _c(
            "dec_w1_n8",
            Bvt32DecW1N8FusedSiluKernel(
                experts=experts,
                topk=topk,
                hidden=hidden,
                inter=intermediate,
                use_pdl=use_pdl,
            ),
            8,
            1,
        )
        dec_w2_64 = _c(
            "dec_w2_64",
            Bvt32DecW2FusedH128Kernel(
                experts=experts,
                hidden=hidden,
                inter=intermediate,
                n_tile=64,
                out_is_fp16=True,
                apply_h128=apply_h128_mid,
                use_pdl=use_pdl,
            ),
            7,
            1,
        )
        dec_w2_32 = _c(
            "dec_w2_32",
            Bvt32DecW2FusedH128Kernel(
                experts=experts,
                hidden=hidden,
                inter=intermediate,
                n_tile=32,
                out_is_fp16=True,
                apply_h128=apply_h128_mid,
                use_pdl=use_pdl,
            ),
            7,
            1,
        )
        m16_w1 = _c(
            "m16_w1",
            Bvt32M16W1Fused8WarpKernel(
                hidden=hidden,
                inter=intermediate,
                apply_h128=apply_h128_mid,
                grid_ctas=n_sms * 2,
                use_pdl=use_pdl,
            ),
            13,
            0,
        )
        m16_w1_4w = _c(
            "m16_w1_4w",
            Bvt32M16W1FusedKernel(
                hidden=hidden,
                inter=intermediate,
                apply_h128=apply_h128_mid,
                grid_ctas=n_sms * 4,
                use_pdl=use_pdl,
            ),
            13,
            0,
        )
        m16_w2 = _c(
            "m16_w2",
            Bvt32M16W2Kernel(
                hidden=hidden,
                inter=intermediate,
                out_is_fp16=True,
                grid_ctas=n_sms * 5,
                use_pdl=use_pdl,
            ),
            12,
            0,
        )
        reduce_topk = _c(
            "reduce_topk",
            Bvt32ReduceTopkKernel(
                experts=experts,
                topk=topk,
                hidden=hidden,
                in_is_fp16=True,
                accumulate_output=False,
                use_pdl=use_pdl,
            ),
            4,
            1,
        )
        reduce_topk_accum = _c(
            "reduce_topk_accum",
            Bvt32ReduceTopkKernel(
                experts=experts,
                topk=topk,
                hidden=hidden,
                in_is_fp16=True,
                accumulate_output=True,
                use_pdl=use_pdl,
            ),
            4,
            1,
        )

        progs = [
            prep_a,
            route_grp_16,
            dec_w1,
            dec_w1_n8,
            dec_w2_64,
            dec_w2_32,
            m16_w1,
            m16_w1_4w,
            m16_w2,
            reduce_topk,
            reduce_topk_accum,
        ]
        route_grp_128 = None
        ws_fc1 = None
        ws_fc2 = None
        if need_prefill:
            route_grp_128 = _c(
                "route_grp_128",
                Bvt32RouteGroupKernel(
                    experts=experts,
                    topk=topk,
                    hidden=hidden,
                    tile_m_shift=7,
                    zero_invalid_routes=True,
                    route_is_fp16=True,
                    use_pdl=use_pdl,
                ),
                9,
                1,
            )
            ws_fc1 = _c(
                "ws_fc1",
                Bvt32WsFc1M128SiluKernel(
                    hidden=hidden,
                    inter=intermediate,
                    apply_h128=apply_h128_mid,
                    grid_ctas=n_sms,
                    use_pdl=use_pdl,
                ),
                13,
                0,
            )
            ws_fc2 = _c(
                "ws_fc2",
                Bvt32WsFc2M128Kernel(
                    hidden=hidden,
                    inter=intermediate,
                    grid_ctas=n_sms * 2,
                    use_pdl=use_pdl,
                ),
                12,
                0,
            )
            progs.extend([route_grp_128, ws_fc1, ws_fc2])

    bundle = Bvt32CompiledPrograms(
        prep_a=prep_a,
        route_grp_16=route_grp_16,
        route_grp_128=route_grp_128,
        dec_w1=dec_w1,
        dec_w1_n8=dec_w1_n8,
        dec_w2_64=dec_w2_64,
        dec_w2_32=dec_w2_32,
        m16_w1=m16_w1,
        m16_w1_4w=m16_w1_4w,
        m16_w2=m16_w2,
        ws_fc1=ws_fc1,
        ws_fc2=ws_fc2,
        reduce_topk=reduce_topk,
        reduce_topk_accum=reduce_topk_accum,
    )
    return attach_programs(bundle, *progs)


def compile_bvt32_programs(
    spec: Bvt32ProgramSpec, tokens: int, ordinal: int = 0
) -> Bvt32CompiledPrograms:
    return _compile_bvt32_bundle(
        spec.experts,
        spec.hidden,
        spec.intermediate,
        spec.topk,
        spec.n_sms,
        spec.apply_h128_in,
        spec.apply_h128_mid,
        spec.use_pdl,
        need_prefill=(int(tokens) > 128),
        ordinal=int(ordinal),
    )


def _bvt32_scratch_layout(
    E: int, H: int, I: int, topk: int, tokens: int
) -> tuple[dict[str, tuple[int, int]], int]:
    M = max(1, int(tokens))
    R = M * topk
    max_tiles = E + R
    r_dec = min(R, 64)
    offsets: dict[str, tuple[int, int]] = {}
    cur = 0

    def alloc(name: str, nbytes: int) -> None:
        nonlocal cur
        offsets[name] = (cur, int(nbytes))
        cur = _align_up(cur + max(int(nbytes), 16), BVT32_ARENA_ALIGNMENT)

    alloc("packed_a", M * H)
    alloc("scale_flat", M * (H // 32))
    # Tight intermediate union: d_act_raw (FP16, R<=64) aliases (d_inter_a, d_inter_sf) (MXFP8)
    mid_base = cur
    mid_mxfp8 = _align_up(R * I) + _align_up(R * (I // 32))
    mid_dec_f16 = _align_up(r_dec * I * 2)
    offsets["d_act_raw"] = (mid_base, r_dec * I * 2)
    offsets["d_inter_a"] = (mid_base, R * I)
    offsets["d_inter_sf"] = (mid_base + _align_up(R * I), R * (I // 32))
    cur = mid_base + max(mid_mxfp8, mid_dec_f16)

    alloc("route_output", R * H * 2)  # FP16 [M, topk, H]
    alloc("d_sorted_tok", R * 4)
    alloc("d_sorted_route", R * 4)
    alloc("d_tile_eid", max_tiles * 4)
    alloc("d_tile_off", max_tiles * 4)
    alloc("d_tile_cnt", max_tiles * 4)
    alloc("d_meta", 16 * 4)
    return offsets, max(cur, BVT32_ARENA_ALIGNMENT)


def bvt32_capacity_scratch_nbytes(spec: Bvt32ProgramSpec, tokens: int) -> int:
    eff = min(max(1, int(tokens)), BVT32_PREFILL_CHUNK_TOKENS)
    return _bvt32_scratch_layout(
        spec.experts, spec.hidden, spec.intermediate, spec.topk, eff
    )[1]


class Bvt32NativeTPMoE:
    """100% Pure-CuTeDSL SM120 BVT v3.2 Routed MoE Runtime."""

    is_v9_e2m1: bool = True
    is_bvt32: bool = True
    full_coupled: bool = True
    deterministic_output: bool = True
    activation = "silu"
    swiglu_clamp_after_silu = False
    codebook = "bvt32-e2m1"
    alphabet = "e2m1"
    scale_format = "sfb127-fp16-row"

    def __init__(
        self,
        tensors: Mapping[str, torch.Tensor],
        metadata: Mapping[str, str],
        *,
        layer: int,
        tp_rank: int,
        world_size: int,
        device: torch.device,
        topk: int,
        hidden: int,
        intermediate: int,
        swiglu_limit: float = 10.0,
        use_pdl: bool = True,
    ):
        self.layer = int(layer)
        self.tp_rank = int(tp_rank)
        self.world_size = int(world_size)
        dev_obj = torch.device(device)
        if dev_obj.type == "cuda" and dev_obj.index is None:
            dev_obj = torch.device("cuda", torch.cuda.current_device())
        self.device = dev_obj
        self.experts = int(
            metadata.get("num_experts", tensors["w1_expert_rates"].shape[0])
        )
        self.hidden = int(hidden)
        self.intermediate = int(intermediate)
        self.topk = int(topk)
        self.swiglu_limit = float(swiglu_limit)
        if not (1 <= self.experts <= 512):
            raise ValueError(
                f"Bvt32NativeTPMoE requires 1 <= experts <= 512, got {self.experts}"
            )
        if not (512 <= self.hidden <= 5120 and self.hidden % 512 == 0):
            raise ValueError(
                f"Bvt32NativeTPMoE requires 512 <= hidden <= 5120 and hidden % 512 == 0, got {self.hidden}"
            )
        if not (128 <= self.intermediate <= 4096 and self.intermediate % 128 == 0):
            raise ValueError(
                "Bvt32NativeTPMoE requires 128 <= intermediate <= 4096 and "
                f"intermediate % 128 == 0, got {self.intermediate}"
            )
        if not (1 <= self.topk <= self.experts):
            raise ValueError(
                f"Bvt32NativeTPMoE requires 1 <= topk <= experts ({self.experts}), got {self.topk}"
            )
        if self.swiglu_limit != 10.0:
            raise ValueError(
                f"Bvt32NativeTPMoE kernels hardcode swiglu_limit=10.0; got {self.swiglu_limit}"
            )
        self.use_pdl = bool(use_pdl)
        self.n_sms = int(get_visible_sm_count(self.device))
        self.apply_h128_in = bool(int(metadata.get("apply_h128_in", "1")))
        self.apply_h128_mid = bool(int(metadata.get("apply_h128_mid", "1")))
        self.sidecar_manifest_sha256: str = ""

        dev = self.device
        self.w1_codes = (
            tensors["w1_codes"].to(device=dev, dtype=torch.uint8).contiguous()
        )
        self.w1_expert_offsets = (
            tensors["w1_expert_offsets"].to(device=dev, dtype=torch.int64).contiguous()
        )
        self.w1_expert_rates = (
            tensors["w1_expert_rates"].to(device=dev, dtype=torch.uint8).contiguous()
        )
        self.w1_row_scales = (
            tensors["w1_row_scales"].to(device=dev, dtype=torch.float16).contiguous()
        )

        self.w2_codes = (
            tensors["w2_codes"].to(device=dev, dtype=torch.uint8).contiguous()
        )
        self.w2_expert_offsets = (
            tensors["w2_expert_offsets"].to(device=dev, dtype=torch.int64).contiguous()
        )
        self.w2_expert_rates = (
            tensors["w2_expert_rates"].to(device=dev, dtype=torch.uint8).contiguous()
        )
        self.w2_row_scales = (
            tensors["w2_row_scales"].to(device=dev, dtype=torch.float16).contiguous()
        )

        # Compatibility dummy unit rotations (unused in bvt32_h128 / skip_output_h512 mode)
        self.gate_up_suh = torch.ones((self.hidden,), dtype=torch.float16, device=dev)
        self.down_svh = torch.ones((self.hidden,), dtype=torch.float16, device=dev)
        self.rate_set = (
            "r175",
            "r200",
            "r225",
            "r250",
            "r275",
            "r300",
            "r350",
            "r400",
            "dual2",
        )
        self._compiled: Bvt32CompiledPrograms | None = None
        self._compiled_max_tokens: int = 0

    @property
    def program_spec(self) -> Bvt32ProgramSpec:
        return Bvt32ProgramSpec(
            experts=self.experts,
            hidden=self.hidden,
            intermediate=self.intermediate,
            topk=self.topk,
            n_sms=self.n_sms,
            apply_h128_in=self.apply_h128_in,
            apply_h128_mid=self.apply_h128_mid,
            use_pdl=self.use_pdl,
        )

    @property
    def persistent_tensors(self) -> tuple[str, ...]:
        return (
            "w1_codes",
            "w1_expert_offsets",
            "w1_expert_rates",
            "w1_row_scales",
            "w2_codes",
            "w2_expert_offsets",
            "w2_expert_rates",
            "w2_row_scales",
            "gate_up_suh",
            "down_svh",
        )

    @property
    def resident_nbytes(self) -> int:
        return sum(
            getattr(self, k).numel() * getattr(self, k).element_size()
            for k in self.persistent_tensors
        )

    def scratch_specs(self, device: torch.device, tokens: int, config=None) -> tuple:
        del config
        return (
            scratch_buffer_spec(
                "trellismx_p8",
                nbytes=bvt32_capacity_scratch_nbytes(self.program_spec, int(tokens)),
                device=device,
                alignment=BVT32_ARENA_ALIGNMENT,
            ),
        )

    def launch_spec(self, config=None) -> Bvt32ProgramSpec:
        del config
        return self.program_spec

    def install_compiled_programs(
        self, programs: Bvt32CompiledPrograms, tokens: int = 0, config=None
    ) -> None:
        del config
        self._compiled = programs
        self._compiled_max_tokens = max(self._compiled_max_tokens, int(tokens))

    def _require_programs(self, tokens: int) -> Bvt32CompiledPrograms:
        need_prefill = int(tokens) > 128
        if self._compiled is None or (need_prefill and self._compiled.ws_fc1 is None):
            ordinal = int(self.device.index) if self.device.index is not None else 0
            self._compiled = compile_bvt32_programs(
                self.program_spec, max(int(tokens), self._compiled_max_tokens), ordinal
            )
            self._compiled_max_tokens = max(self._compiled_max_tokens, int(tokens))
        return self._compiled

    def scratch_views(
        self, tokens: int, scratch: torch.Tensor, config=None
    ) -> dict[str, torch.Tensor]:
        del config
        M = max(1, int(tokens))
        offs, req = _bvt32_scratch_layout(
            self.experts, self.hidden, self.intermediate, self.topk, M
        )
        if scratch.numel() * scratch.element_size() < req:
            raise ValueError(
                f"Bvt32 scratch too small: {scratch.numel() * scratch.element_size()} < {req}"
            )
        raw = scratch.view(torch.uint8)
        pa_off, pa_nb = offs["packed_a"]
        sf_off, sf_nb = offs["scale_flat"]
        ro_off, ro_nb = offs["route_output"]
        return {
            "packed_a": raw[pa_off : pa_off + pa_nb].view(M, self.hidden),
            "scale_flat": raw[sf_off : sf_off + sf_nb].view(M, self.hidden // 32),
            "route_output": raw[ro_off : ro_off + ro_nb]
            .view(torch.float16)
            .view(M, self.topk, self.hidden),
            "gate_up_suh": self.gate_up_suh,
            "down_svh": self.down_svh,
            "supports_prepacked_input": True,
            "p8_input_mode": "bvt32_h128",
            "rp2_stride": 0,
            "fp16_route_output": True,
        }

    def _run_chunk(
        self,
        x: torch.Tensor | None,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor | None,
        output: torch.Tensor | None,
        *,
        scratch: torch.Tensor,
        prepacked_input: bool,
        per_route_out: bool,
        accumulate_output: bool = False,
        force_regime: int = -1,
    ) -> torch.Tensor:
        M = int(topk_ids.shape[0])
        R = M * self.topk
        progs = self._require_programs(M)
        offs, req = _bvt32_scratch_layout(
            self.experts, self.hidden, self.intermediate, self.topk, M
        )
        raw = scratch.view(torch.uint8)
        if raw.numel() < req:
            raise ValueError(
                f"Bvt32 scratch too small for M={M}: {raw.numel()} < {req}"
            )

        def v(name: str) -> torch.Tensor:
            o, nb = offs[name]
            return raw[o : o + nb]

        with torch.cuda.device(self.device):
            stream = current_cuda_stream()
            p_pa = _ptr(v("packed_a"))
            p_sf = _ptr(v("scale_flat"))

            if not prepacked_input:
                assert x is not None
                x_c = x if x.is_contiguous() else x.contiguous()
                progs.prep_a(_ptr(x_c), p_pa, p_sf, Int32(M), stream)

            regime = int(force_regime)
            if regime < 0:
                if M <= 128 and R <= 32:
                    regime = 0
                elif M <= 128:
                    regime = 1
                else:
                    regime = 2

            ids_c = (
                topk_ids
                if (topk_ids.dtype == torch.int32 and topk_ids.is_contiguous())
                else topk_ids.to(torch.int32).contiguous()
            )
            route_buf = (
                output
                if (per_route_out and output is not None)
                else v("route_output")
                .view(torch.float16)
                .view(M, self.topk, self.hidden)
            )
            p_rt = _ptr(route_buf)

            p_w1c, p_w1o, p_w1r, p_w1s = (
                _ptr(self.w1_codes),
                _ptr(self.w1_expert_offsets),
                _ptr(self.w1_expert_rates),
                _ptr(self.w1_row_scales),
            )
            p_w2c, p_w2o, p_w2r, p_w2s = (
                _ptr(self.w2_codes),
                _ptr(self.w2_expert_offsets),
                _ptr(self.w2_expert_rates),
                _ptr(self.w2_row_scales),
            )
            p_ids = _ptr(ids_c)

            if regime == 0:
                p_act = _ptr(v("d_act_raw"))
                if (self.intermediate // 16) * R <= self.n_sms * 14:
                    progs.dec_w1_n8(
                        p_w1c,
                        p_w1o,
                        p_w1r,
                        p_w1s,
                        p_pa,
                        p_sf,
                        p_ids,
                        p_act,
                        Int32(R),
                        stream,
                    )
                else:
                    progs.dec_w1(
                        p_w1c,
                        p_w1o,
                        p_w1r,
                        p_w1s,
                        p_pa,
                        p_sf,
                        p_ids,
                        p_act,
                        Int32(R),
                        stream,
                    )
                n64_ctas = (self.hidden // 64) * R
                if n64_ctas <= self.n_sms * 14:
                    progs.dec_w2_32(
                        p_w2c, p_w2o, p_w2r, p_w2s, p_act, p_ids, p_rt, Int32(R), stream
                    )
                else:
                    progs.dec_w2_64(
                        p_w2c, p_w2o, p_w2r, p_w2s, p_act, p_ids, p_rt, Int32(R), stream
                    )
            elif regime == 1:
                p_stok, p_srt = _ptr(v("d_sorted_tok")), _ptr(v("d_sorted_route"))
                p_teid, p_toff, p_tcnt, p_meta = (
                    _ptr(v("d_tile_eid")),
                    _ptr(v("d_tile_off")),
                    _ptr(v("d_tile_cnt")),
                    _ptr(v("d_meta")),
                )
                p_ia, p_isf = _ptr(v("d_inter_a")), _ptr(v("d_inter_sf"))
                progs.route_grp_16(
                    p_ids,
                    p_w1r,
                    p_stok,
                    p_srt,
                    p_teid,
                    p_toff,
                    p_tcnt,
                    p_meta,
                    p_rt,
                    Int32(M),
                    stream,
                )
                if M <= 64:
                    progs.m16_w1(
                        p_w1c,
                        p_w1o,
                        p_w1r,
                        p_w1s,
                        p_pa,
                        p_sf,
                        p_stok,
                        p_teid,
                        p_toff,
                        p_tcnt,
                        p_meta,
                        p_ia,
                        p_isf,
                        stream,
                    )
                else:
                    progs.m16_w1_4w(
                        p_w1c,
                        p_w1o,
                        p_w1r,
                        p_w1s,
                        p_pa,
                        p_sf,
                        p_stok,
                        p_teid,
                        p_toff,
                        p_tcnt,
                        p_meta,
                        p_ia,
                        p_isf,
                        stream,
                    )
                progs.m16_w2(
                    p_w2c,
                    p_w2o,
                    p_w2r,
                    p_w2s,
                    p_ia,
                    p_isf,
                    p_srt,
                    p_teid,
                    p_toff,
                    p_tcnt,
                    p_meta,
                    p_rt,
                    stream,
                )
            else:
                p_stok, p_srt = _ptr(v("d_sorted_tok")), _ptr(v("d_sorted_route"))
                p_teid, p_toff, p_tcnt, p_meta = (
                    _ptr(v("d_tile_eid")),
                    _ptr(v("d_tile_off")),
                    _ptr(v("d_tile_cnt")),
                    _ptr(v("d_meta")),
                )
                p_ia, p_isf = _ptr(v("d_inter_a")), _ptr(v("d_inter_sf"))
                progs.route_grp_128(
                    p_ids,
                    p_w1r,
                    p_stok,
                    p_srt,
                    p_teid,
                    p_toff,
                    p_tcnt,
                    p_meta,
                    p_rt,
                    Int32(M),
                    stream,
                )
                progs.ws_fc1(
                    p_w1c,
                    p_w1o,
                    p_w1r,
                    p_w1s,
                    p_pa,
                    p_sf,
                    p_stok,
                    p_teid,
                    p_toff,
                    p_tcnt,
                    p_meta,
                    p_ia,
                    p_isf,
                    stream,
                )
                progs.ws_fc2(
                    p_w2c,
                    p_w2o,
                    p_w2r,
                    p_w2s,
                    p_ia,
                    p_isf,
                    p_srt,
                    p_teid,
                    p_toff,
                    p_tcnt,
                    p_meta,
                    p_rt,
                    stream,
                )

            if per_route_out:
                return route_buf

            assert topk_weights is not None
            if accumulate_output and output is None:
                raise ValueError(
                    "Bvt32NativeTPMoE skip_zero_scatter=True requires a caller-owned output tensor"
                )
            wts_c = (
                topk_weights
                if (
                    topk_weights.dtype == torch.float32 and topk_weights.is_contiguous()
                )
                else topk_weights.to(torch.float32).contiguous()
            )
            out_bf16 = (
                output
                if output is not None
                else torch.empty(
                    (M, self.hidden), dtype=torch.bfloat16, device=self.device
                )
            )
            reducer = (
                progs.reduce_topk_accum if accumulate_output else progs.reduce_topk
            )
            reducer(p_rt, p_ids, _ptr(wts_c), _ptr(out_bf16), Int32(M), stream)
            return out_bf16

    def run_routed_fc1_fc2(
        self,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        *,
        scratch: torch.Tensor,
        config=None,
        prepacked_input: bool = True,
    ) -> tuple[torch.Tensor, bool]:
        """Stage-2 entry for persistent_decode (returns FP16 [M, topk, H] route_output, True)."""
        del config, topk_weights
        route_buf = self._run_chunk(
            None,
            topk_ids,
            None,
            None,
            scratch=scratch,
            prepacked_input=prepacked_input,
            per_route_out=True,
        )
        return route_buf, True

    def __call__(
        self,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        output: torch.Tensor | None = None,
        *,
        scratch: torch.Tensor,
        config=None,
        reserve_sms: int = 0,
        skip_zero_scatter: bool = False,
        force_regime: int = -1,
    ) -> torch.Tensor:
        del config, reserve_sms
        M = int(x.shape[0])
        acc = bool(skip_zero_scatter)
        if acc and output is None:
            raise ValueError(
                "Bvt32NativeTPMoE skip_zero_scatter=True requires a caller-owned output tensor"
            )
        out = (
            output
            if output is not None
            else torch.empty((M, self.hidden), dtype=torch.bfloat16, device=self.device)
        )
        if M == 0:
            return out
        if M <= BVT32_PREFILL_CHUNK_TOKENS:
            return self._run_chunk(
                x,
                topk_ids,
                topk_weights,
                out,
                scratch=scratch,
                prepacked_input=False,
                per_route_out=False,
                accumulate_output=acc,
                force_regime=force_regime,
            )
        for off in range(0, M, BVT32_PREFILL_CHUNK_TOKENS):
            end = min(off + BVT32_PREFILL_CHUNK_TOKENS, M)
            self._run_chunk(
                x[off:end],
                topk_ids[off:end],
                topk_weights[off:end],
                out[off:end],
                scratch=scratch,
                prepacked_input=False,
                per_route_out=False,
                accumulate_output=acc,
                force_regime=force_regime,
            )
        return out
