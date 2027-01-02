# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""100% Pure-CuTeDSL SM120 BVT v3.3 PAIR8K Routed MoE Runtime (Zero .cu/.so/ctypes).

Single-plane E4M3xE4M3 variable/per-rate SMEM pair-LUT (default 8 KiB) across 6 convex-hull rates {0=R150, 1=R200, 3=R250, 5=R300, 6=R350, 7=R400}
with 0 scale bytes (sfb=127), 0 dual-plane MMA doubling, L1::no_allocate L2::evict_first weight streaming,
1-wave Multi-N Regime-0 decode, 4W/8W spill-free Regime-1 QMMA, and warp-specialized Regime-2 prefill.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import torch
import cutlass

if TYPE_CHECKING:
    import numpy as np
import cutlass.cute as cute
from cutlass.cute.runtime import make_ptr
from cutlass.cutlass_dsl import Int32

from b12x._lib.compile_plan import attach_programs, compile_only_launches_enabled
from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile
from b12x._lib.program_cache import program_cache
from b12x._lib.scratch import scratch_buffer_spec
import cuda.bindings.driver as cuda

from b12x._lib.utils.device import (
    current_cuda_stream,
    effective_cooperative_sms,
    get_visible_sm_count,
    validate_reserve_sms,
)
from b12x._lib.utils.dsmem import _occupancy_query_prohibited, _resolve_cu_function
from b12x.moe._shared.p8.bvt32.kernels_decode import (
    Bvt32PrepAMxfp8Kernel,
    Bvt32ReduceTopkKernel,
    Bvt32RouteGroupKernel,
)
from b12x.moe._shared.p8.bvt32.runtime import (
    BVT32_ARENA_ALIGNMENT,
    BVT32_PREFILL_CHUNK_TOKENS,
    _bvt32_scratch_layout,
    _fake_ptrs,
    _ptr,
)
from b12x.moe._shared.p8.bvt.kernels_decode import (
    M16_W1_4W_BASE_SMEM_U32,
    M16_W1_8W_BASE_SMEM_U32,
    M16_W2_BASE_SMEM_U32,
    BvtDecW1N8FusedSiluKernel,
    BvtDecW1N16FusedSiluKernel,
    BvtDecW1N16SplitKKernel,
    BvtDecW1SplitKReduceKernel,
    BvtDecW2FusedH128Kernel,
    BvtM16W1Fused4WarpKernel,
    BvtM16W1Fused8WarpKernel,
    BvtM16W2Kernel,
    _resolve_allow_dual2,
    dec_w1_n8_smem_u32,
    dec_w1_n16_smem_u32,
    dec_w2_smem_u32,
)
from b12x.moe._shared.p8.bvt.dual_atom_decode import (
    BVT_DUAL_ATOM_MAX_TOKENS,
    DUAL_FLAG_ACCUMULATE,
    DUAL_FLAG_PER_ROUTE_OUT,
    DUAL_FLAG_PREPACKED_INPUT,
    DUAL_FLAG_SKIP_NEGATIVE,
    _bvt_dual_atom_scratch_layout,
    compile_bvt_dual_atom_program,
    compile_bvt_mask_inactive_program,
    init_bvt_dual_atom_sync,
    launch_bvt_dual_atom_decode,
)
from b12x.moe._shared.p8.bvt.kernels_prefill import (
    WS_FC1_BASE_SMEM_U32,
    WS_FC2_1PASS_BASE_SMEM_U32,
    WS_FC2_BASE_SMEM_U32,
    BvtCastF32ToBf16Kernel,
    BvtWsFc1M128SiluKernel,
    BvtWsFc2M128Kernel,
    BvtZeroBf16Kernel,
    BvtZeroF32Kernel,
)
from b12x.moe._shared.p8.bvt.ops import (
    DUAL2_HI_RATE_IDS,
    DUAL2_RATE_IDS,
    N32K64_DEFAULT_SBITS_PACKED,
    N32K64_RATE_SBITS_FLAGSHIP,
    pack_n32k64_rate_sbits,
)
from b12x.moe._shared.p8.bvt.lut import (
    CODEC_CONTRACT_PAIR_E4M3_V1,
    PAIR8K_RATE_ID_NAMES,
    SIGN_XOR_MODES,
    TILE_LAYOUTS,
    SUPPORTED_ACTIVATIONS,
    build_canonical_pair8k_u16,
    codebook_lut_sha256,
    validate_codebook_lut_u16,
    validate_pair8k_expert_rates,
)
from b12x.moe._shared.p8.bvt.tuning import (
    BVT_WS_F32_CHUNK_TOKENS,
    bvt_chunk_tokens,
    bvt_launch_spec,
)

BVT_COMPILE_VERSION = 39
_SM120_MAX_SMEM_BYTES = 99 * 1024
BVT_PROGRAM_FACTORY = __name__ + ":compile_bvt_programs"
BVT_MULTI_ATOM_PROGRAM_FACTORY = __name__ + ":compile_bvt_multi_atom_programs"


def _ptr_addr(addr: int):
    return make_ptr(cutlass.Uint8, int(addr), cute.AddressSpace.gmem, assumed_align=16)


def _pick_n_rep(n_tiles: int, n_routes: int, target_ctas: int) -> int:
    """Choose largest divisor n_rep of n_tiles such that (n_tiles // n_rep) * n_routes >= target_ctas."""
    best = 1
    for rep in (1, 2, 4, 8):
        if n_tiles % rep == 0 and (n_tiles // rep) * n_routes >= target_ctas:
            best = rep
    return best


_L2_PERSIST_MIN_HEADROOM_BYTES = 32 * 1024 * 1024
_L2_PERSIST_CAPS: dict[int, tuple[int, int, int]] = {}
_L2_PERSIST_LIMIT_SET: dict[int, int] = {}


def _access_policy_window_attr_id():
    attr_id = getattr(
        cuda.CUstreamAttrID, "CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW", None
    )
    if attr_id is not None:
        return attr_id
    return cuda.CUstreamAttrID.CU_LAUNCH_ATTRIBUTE_ACCESS_POLICY_WINDOW


def _is_stream_capturing(stream: cuda.CUstream) -> bool:
    st_cap, cap_status = cuda.cuStreamIsCapturing(stream)
    if st_cap != cuda.CUresult.CUDA_SUCCESS:
        return True
    return cap_status != cuda.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_NONE


def _is_stream_idle(stream: cuda.CUstream) -> bool:
    """Return True only when ``stream`` has no pending work (including stream gates).

    ``cuCtxSetLimit`` synchronizes the CUDA context and will ABBA-deadlock if
    called while ``stream`` is blocked on a host-released ``cuStreamWaitValue32``
    gate (such as ``b12x`` autotuning's ``_StreamGate.hold``) or stall pipelining
    if kernels are already queued on ``stream``.
    """
    st = cuda.cuStreamQuery(stream)[0]
    return st == cuda.CUresult.CUDA_SUCCESS


def _query_l2_persist_caps(ordinal: int) -> tuple[int, int, int]:
    caps = _L2_PERSIST_CAPS.get(ordinal)
    if caps is not None:
        return caps
    st_dev, cu_dev = cuda.cuDeviceGet(ordinal)
    if st_dev != cuda.CUresult.CUDA_SUCCESS:
        _L2_PERSIST_CAPS[ordinal] = (0, 0, 0)
        return (0, 0, 0)
    st_l2, l2_total = cuda.cuDeviceGetAttribute(
        cuda.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE,
        cu_dev,
    )
    st_p, max_p = cuda.cuDeviceGetAttribute(
        cuda.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE,
        cu_dev,
    )
    st_w, max_w = cuda.cuDeviceGetAttribute(
        cuda.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE,
        cu_dev,
    )
    if (
        st_l2 != cuda.CUresult.CUDA_SUCCESS
        or st_p != cuda.CUresult.CUDA_SUCCESS
        or st_w != cuda.CUresult.CUDA_SUCCESS
        or int(l2_total) <= 0
        or int(max_p) <= 0
        or int(max_w) <= 0
    ):
        _L2_PERSIST_CAPS[ordinal] = (0, 0, 0)
        return (0, 0, 0)
    caps = (int(l2_total), int(max_p), int(max_w))
    _L2_PERSIST_CAPS[ordinal] = caps
    return caps


def _ensure_ws_f32_l2_limit(
    nbytes: int,
    device: torch.device,
    stream: cuda.CUstream | None = None,
) -> bool:
    """Ensure context persisting-L2 limit covers ``nbytes`` without blocking active streams.

    Skips compact-L2 GPUs (e.g. 24 MiB GB10) via the 32 MiB streaming-headroom
    floor, respects any higher limit already set by ``configure_l2_persistence()``,
    and refuses to invoke synchronizing ``cuCtxSetLimit`` while ``stream`` is
    capturing or has queued work (including ``cuStreamWaitValue32`` tuning gates).
    """
    if device.type != "cuda" or nbytes <= 0 or not torch.cuda.is_available():
        return False
    ordinal = (
        int(device.index)
        if device.index is not None
        else int(torch.cuda.current_device())
    )
    try:
        l2_total, max_p, max_w = _query_l2_persist_caps(ordinal)
        req = int(nbytes)
        if (
            l2_total <= 0
            or max_p <= 0
            or max_w <= 0
            or req > max_p
            or req > max_w
            or (l2_total - req) < _L2_PERSIST_MIN_HEADROOM_BYTES
        ):
            return False
        cur_limit = _L2_PERSIST_LIMIT_SET.get(ordinal, 0)
        if cur_limit < req:
            get_limit = getattr(cuda, "cuCtxGetLimit", None)
            if get_limit is not None:
                st_get, hw_limit = get_limit(
                    cuda.CUlimit.CU_LIMIT_PERSISTING_L2_CACHE_SIZE
                )
                if st_get == cuda.CUresult.CUDA_SUCCESS:
                    cur_limit = max(cur_limit, int(hw_limit))
                    if cur_limit > 0:
                        _L2_PERSIST_LIMIT_SET[ordinal] = cur_limit
        if cur_limit >= req:
            return True
        if stream is not None and (
            _is_stream_capturing(stream) or not _is_stream_idle(stream)
        ):
            return False
        st_lim = cuda.cuCtxSetLimit(
            cuda.CUlimit.CU_LIMIT_PERSISTING_L2_CACHE_SIZE, req
        )[0]
        if st_lim != cuda.CUresult.CUDA_SUCCESS:
            return False
        _L2_PERSIST_LIMIT_SET[ordinal] = req
        return True
    except Exception:
        return False


def _pin_ws_f32_accum_l2(
    base_ptr: int,
    nbytes: int,
    device: torch.device,
    stream: cuda.CUstream,
) -> bool:
    """Pin L2-resident FP32 accumulation buffer via async stream accessPolicyWindow."""
    if not _ensure_ws_f32_l2_limit(nbytes, device, stream):
        return False
    try:
        attr_val = cuda.CUstreamAttrValue()
        win = attr_val.accessPolicyWindow
        win.base_ptr = int(base_ptr)
        win.num_bytes = int(nbytes)
        win.hitRatio = 1.0
        win.hitProp = cuda.CUaccessProperty.CU_ACCESS_PROPERTY_PERSISTING
        win.missProp = cuda.CUaccessProperty.CU_ACCESS_PROPERTY_STREAMING
        st = cuda.cuStreamSetAttribute(
            stream, _access_policy_window_attr_id(), attr_val
        )[0]
        return st == cuda.CUresult.CUDA_SUCCESS
    except Exception:
        return False


def _reset_ws_f32_accum_l2(
    stream: cuda.CUstream,
    device: torch.device | None = None,
) -> None:
    """Async stream-ordered reset of the accessPolicyWindow to NORMAL.

    Intentionally does NOT call ``cuCtxSetLimit(..., 0)``: context-wide limit
    mutation is unsynchronized with in-flight ``ws_fc2`` launches, wipes out
    persistent-decode ``configure_l2_persistence()``, disables pinning inside
    captured CUDA graphs, and deadlocks stream-gated autotuning. Compact-L2
    devices (e.g. GB10) never raise the context limit due to the 32 MiB
    streaming-headroom check in ``_ensure_ws_f32_l2_limit``.
    """
    del device
    try:
        attr_val = cuda.CUstreamAttrValue()
        win = attr_val.accessPolicyWindow
        win.base_ptr = 0
        win.num_bytes = 0
        win.hitRatio = 0.0
        win.hitProp = cuda.CUaccessProperty.CU_ACCESS_PROPERTY_NORMAL
        win.missProp = cuda.CUaccessProperty.CU_ACCESS_PROPERTY_NORMAL
        cuda.cuStreamSetAttribute(stream, _access_policy_window_attr_id(), attr_val)
    except Exception:
        pass


@dataclass(frozen=True)
class BvtProgramSpec:
    experts: int
    hidden: int
    intermediate: int
    topk: int
    apply_h128_in: bool = True
    apply_h128_mid: bool = True
    gated: bool = True
    activation: str = "silu"
    clamp_scale: float = 10.0
    lut_entries: int = 4096
    per_rate_lut: bool = False
    sign_xor_mode: str = "pair_msb"
    w1_sign_xor_mode: str | None = None
    w2_sign_xor_mode: str | None = None
    w2_lut_entries: int | None = None
    w2_per_rate_lut: bool | None = None
    allow_dual2_w1: bool | None = None
    allow_dual2_w2: bool | None = None
    allow_dual2_hi_w1: bool | None = None
    allow_dual2_hi_w2: bool | None = None
    tile_layout: str = "n16k128"
    rate_s_bits_packed: int = N32K64_DEFAULT_SBITS_PACKED
    use_pdl: bool = True
    use_noalloc: bool = True
    dec_w1_pre_expand_x: bool = False
    m16_w2_ctas_per_sm: int = 6
    m16_w2_max_regs: int = 80
    regime0_max_r: int = 48
    regime1_max_m: int = 1024
    m16_w1_4w_min_m: int = 48
    route_out_fp16: bool = False
    deterministic_prefill: bool = False
    arm: str = "auto"
    is_v9_e2m1: bool = True
    is_bvt32: bool = True
    is_bvt_pair8k: bool = True
    mac_override: int | None = None
    grouped_tile_m: int = 64
    csf_inline_scales: bool = False
    rp2_stride: int = 0
    direct_tokens: int = 128
    external_stream_pool: bool = False
    num_atoms: int = 1
    dual_atom_max_m: int = 4


@dataclass(frozen=True)
class BvtCompiledPrograms:
    prep_a: object
    route_grp_16: object
    route_grp_16_zero: object
    route_grp_128: object
    dec_w1_n8: object
    dec_w1_n16: object
    dec_w2_64: object
    dec_w2_32: object
    m16_w1_8w: object
    m16_w1_4w: object
    m16_w2: object
    ws_fc1: object
    ws_fc2: object
    zero_f32: object
    cast_f32: object
    cast_f32_accum: object
    reduce_topk: object
    reduce_topk_accum: object
    dec_w1_n16_splitk: Any = None
    dec_w1_splitk_reduce: Any = None
    dec_w1_n16_reuse: Any = None
    zero_bf16: Any = None
    mask_inactive: Any = None

    def __post_init__(self):
        # Active CTAs per SM of both W1 programs, by device.
        object.__setattr__(self, "_w1_residency", {})

    def select_w1_n16(self, blocks: int, sms: int, device: torch.device):
        """Pay for the extra barrier only when it removes a wave."""
        stock, reuse = self.dec_w1_n16, self.dec_w1_n16_reuse
        if reuse is None or sms <= 0 or device.type != "cuda":
            return stock
        resident = self._w1_residency.get(device)
        if resident is None:
            with torch.cuda.device(device):
                if (
                    _occupancy_query_prohibited()
                    or compile_only_launches_enabled()
                    or torch.cuda.is_current_stream_capturing()
                ):
                    return stock
                counts = []
                for program in (stock, reuse):
                    try:
                        func = _resolve_cu_function(program)
                    except RuntimeError:
                        return stock
                    if func is None:
                        return stock
                    # Both use 128 threads and only static shared memory.
                    status, count = cuda.cuOccupancyMaxActiveBlocksPerMultiprocessor(
                        func, 128, 0
                    )
                    if status != cuda.CUresult.CUDA_SUCCESS or count <= 0:
                        return stock
                    counts.append(int(count))
                resident = self._w1_residency[device] = (counts[0], counts[1])
        stock_ctas, reuse_ctas = resident
        # Recompute waves for the current stream's effective SM count.
        stock_waves = math.ceil(blocks / (sms * stock_ctas))
        reuse_waves = math.ceil(blocks / (sms * reuse_ctas))
        if stock_waves == reuse_waves + 1:
            return reuse
        return stock


@dataclass(frozen=True)
class BvtMultiAtomCompiledPrograms:
    atom_programs: BvtCompiledPrograms
    dual_atom_decode: Any = None
    dual_atom_target_ctas_per_sm: int = 1


@program_cache
def _compile_bvt_bundle(
    experts: int,
    hidden: int,
    intermediate: int,
    topk: int,
    apply_h128_in: bool,
    apply_h128_mid: bool,
    gated: bool,
    activation: str,
    clamp_scale: float,
    lut_entries: int,
    per_rate_lut: bool,
    sign_xor_mode: str,
    tile_layout: str,
    rate_s_bits_packed: int,
    use_pdl: bool,
    use_noalloc: bool,
    dec_w1_pre_expand_x: bool,
    m16_w2_max_regs: int,
    need_prefill: bool,
    ordinal: int = 0,
    route_out_fp16: bool = False,
    external_stream_pool: bool = False,
    w1_sign_xor_mode: str | None = None,
    w2_sign_xor_mode: str | None = None,
    w2_lut_entries: int | None = None,
    w2_per_rate_lut: bool | None = None,
    allow_dual2_w1: bool | None = None,
    allow_dual2_w2: bool | None = None,
    allow_dual2_hi_w1: bool | None = None,
    allow_dual2_hi_w2: bool | None = None,
) -> BvtCompiledPrograms:
    dev_idx = int(ordinal)
    with torch.cuda.device(dev_idx):
        stream = current_cuda_stream()
        w1_xor = str(sign_xor_mode if w1_sign_xor_mode is None else w1_sign_xor_mode)
        w2_xor = str(sign_xor_mode if w2_sign_xor_mode is None else w2_sign_xor_mode)
        w2_lut_n = int(lut_entries if w2_lut_entries is None else w2_lut_entries)
        w2_prl = bool(per_rate_lut if w2_per_rate_lut is None else w2_per_rate_lut)
        d2_w1, d2_hi_w1 = _resolve_allow_dual2(
            tile_layout,
            w1_xor,
            int(lut_entries),
            allow_dual2_w1,
            allow_dual2_hi_w1,
        )
        d2_w2, d2_hi_w2 = _resolve_allow_dual2(
            tile_layout,
            w2_xor,
            w2_lut_n,
            allow_dual2_w2,
            allow_dual2_hi_w2,
        )
        w1_codec_key = (
            int(lut_entries),
            bool(per_rate_lut),
            w1_xor,
            str(tile_layout),
            int(rate_s_bits_packed),
            bool(d2_w1),
            bool(d2_hi_w1),
        )
        w2_codec_key = (
            w2_lut_n,
            w2_prl,
            w2_xor,
            str(tile_layout),
            int(rate_s_bits_packed),
            bool(d2_w2),
            bool(d2_hi_w2),
        )
        act_key = (
            bool(gated),
            str(activation),
            float(clamp_scale),
        )

        def _c(
            name: str,
            kern,
            n_ptrs: int,
            n_i32: int,
            key: tuple,
            ptxas_extra: str = "",
        ):
            max_regs = getattr(kern, "max_rregcount", None)
            p_opts = []
            if max_regs is not None:
                p_opts.append(f"--maxrregcount={int(max_regs)}")
            if ptxas_extra:
                p_opts.append(ptxas_extra)
            if p_opts:
                joined = " ".join(p_opts)
                opt = (
                    f"--opt-level 3 --ptxas-options='{joined}'"
                    if " " in joined
                    else f"--opt-level 3 --ptxas-options={joined}"
                )
            else:
                opt = "--opt-level 3"
            args = (
                _fake_ptrs(n_ptrs) + tuple(Int32(0) for _ in range(n_i32)) + (stream,)
            )
            return b12x_compile(
                kern,
                *args,
                options=opt,
                compile_spec=KernelCompileSpec.from_key(
                    f"bvt_p8k.{name}", BVT_COMPILE_VERSION, key
                ),
            )

        prep_a = _c(
            "prep_a",
            Bvt32PrepAMxfp8Kernel(
                hidden=hidden, apply_h128=apply_h128_in, use_pdl=use_pdl
            ),
            3,
            1,
            (hidden, apply_h128_in, use_pdl),
        )
        route_grp_16 = _c(
            "route_grp_16",
            Bvt32RouteGroupKernel(
                experts=experts,
                topk=topk,
                hidden=hidden,
                tile_m_shift=4,
                zero_invalid_routes=False,
                route_is_fp16=True,
                use_pdl=use_pdl,
            ),
            9,
            1,
            (experts, topk, hidden, use_pdl),
        )
        route_grp_16_zero = _c(
            "route_grp_16_zero",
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
            (experts, topk, hidden, use_pdl),
        )
        dec_w1_n8 = None
        if str(tile_layout) == "n16k128":
            dec_w1_n8 = _c(
                "dec_w1_n8",
                BvtDecW1N8FusedSiluKernel(
                    experts=experts,
                    topk=topk,
                    hidden=hidden,
                    inter=intermediate,
                    gated=gated,
                    activation=activation,
                    clamp_scale=clamp_scale,
                    lut_entries=lut_entries,
                    per_rate_lut=per_rate_lut,
                    sign_xor_mode=w1_xor,
                    tile_layout=tile_layout,
                    use_noalloc=use_noalloc,
                    use_pdl=use_pdl,
                    rate_s_bits_packed=rate_s_bits_packed,
                    allow_dual2=d2_w1,
                    allow_dual2_hi=d2_hi_w1,
                ),
                9,
                1,
                (
                    experts,
                    topk,
                    hidden,
                    intermediate,
                    *act_key,
                    *w1_codec_key,
                    use_noalloc,
                    use_pdl,
                ),
            )

        def _w1_n16(**kwargs):
            return BvtDecW1N16FusedSiluKernel(
                experts=experts,
                topk=topk,
                hidden=hidden,
                inter=intermediate,
                gated=gated,
                activation=activation,
                clamp_scale=clamp_scale,
                lut_entries=lut_entries,
                per_rate_lut=per_rate_lut,
                sign_xor_mode=w1_xor,
                tile_layout=tile_layout,
                pre_expand_x=dec_w1_pre_expand_x,
                use_noalloc=use_noalloc,
                use_pdl=use_pdl,
                rate_s_bits_packed=rate_s_bits_packed,
                allow_dual2=d2_w1,
                allow_dual2_hi=d2_hi_w1,
                **kwargs,
            )

        w1_n16_key = (
            experts,
            topk,
            hidden,
            intermediate,
            *act_key,
            *w1_codec_key,
            dec_w1_pre_expand_x,
            use_noalloc,
            use_pdl,
        )
        dec_w1_n16 = _c("dec_w1_n16", _w1_n16(), 9, 2, w1_n16_key)
        dec_w1_n16_reuse = None
        if (
            tile_layout == "hyb_n32k64"
            and w1_xor == "hash_msb_d2"
            and not d2_w1
            and not dec_w1_pre_expand_x
            and (hidden, intermediate, lut_entries) == (5120, 1152, 4096)
        ):
            dec_w1_n16_reuse = _c(
                "dec_w1_n16_reuse",
                _w1_n16(reuse_x=True, max_rregcount=72),
                9,
                2,
                w1_n16_key,
                ptxas_extra="--override-directive-values",
            )
        dec_w1_n16_splitk = None
        dec_w1_splitk_reduce = None
        if str(tile_layout) in ("hyb_4x32", "hyb_n32k64"):
            dec_w1_n16_splitk = _c(
                "dec_w1_n16_splitk",
                BvtDecW1N16SplitKKernel(
                    experts=experts,
                    topk=topk,
                    hidden=hidden,
                    inter=intermediate,
                    gated=gated,
                    lut_entries=lut_entries,
                    per_rate_lut=per_rate_lut,
                    sign_xor_mode=w1_xor,
                    tile_layout=tile_layout,
                    pre_expand_x=dec_w1_pre_expand_x,
                    use_noalloc=use_noalloc,
                    use_pdl=use_pdl,
                    rate_s_bits_packed=rate_s_bits_packed,
                    allow_dual2=d2_w1,
                    allow_dual2_hi=d2_hi_w1,
                ),
                8,
                3,
                (
                    experts,
                    topk,
                    hidden,
                    intermediate,
                    bool(gated),
                    *w1_codec_key,
                    dec_w1_pre_expand_x,
                    use_noalloc,
                    use_pdl,
                ),
            )
            dec_w1_splitk_reduce = _c(
                "dec_w1_splitk_reduce",
                BvtDecW1SplitKReduceKernel(
                    experts=experts,
                    inter=intermediate,
                    gated=gated,
                    activation=activation,
                    clamp_scale=clamp_scale,
                    use_pdl=use_pdl,
                ),
                4,
                2,
                (experts, intermediate, *act_key, use_pdl),
            )
        dec_w2_64 = _c(
            "dec_w2_64",
            BvtDecW2FusedH128Kernel(
                experts=experts,
                hidden=hidden,
                inter=intermediate,
                n_tile=64,
                out_is_fp16=True,
                apply_h128=apply_h128_mid,
                lut_entries=w2_lut_n,
                per_rate_lut=w2_prl,
                sign_xor_mode=w2_xor,
                tile_layout=tile_layout,
                use_noalloc=use_noalloc,
                use_pdl=use_pdl,
                rate_s_bits_packed=rate_s_bits_packed,
                allow_dual2=d2_w2,
                allow_dual2_hi=d2_hi_w2,
            ),
            8,
            2,
            (
                experts,
                hidden,
                intermediate,
                apply_h128_mid,
                *w2_codec_key,
                use_noalloc,
                use_pdl,
            ),
            # The .reqntid block size makes ptxas ignore --maxrregcount (65 registers, 7 CTAs/SM).
            ptxas_extra="--override-directive-values",
        )
        dec_w2_32 = _c(
            "dec_w2_32",
            BvtDecW2FusedH128Kernel(
                experts=experts,
                hidden=hidden,
                inter=intermediate,
                n_tile=32,
                out_is_fp16=True,
                apply_h128=apply_h128_mid,
                lut_entries=w2_lut_n,
                per_rate_lut=w2_prl,
                sign_xor_mode=w2_xor,
                tile_layout=tile_layout,
                use_noalloc=use_noalloc,
                use_pdl=use_pdl,
                rate_s_bits_packed=rate_s_bits_packed,
                allow_dual2=d2_w2,
                allow_dual2_hi=d2_hi_w2,
            ),
            8,
            2,
            (
                experts,
                hidden,
                intermediate,
                apply_h128_mid,
                *w2_codec_key,
                use_noalloc,
                use_pdl,
            ),
            # The .reqntid block size makes ptxas ignore --maxrregcount (65 registers, 7 CTAs/SM).
            ptxas_extra="--override-directive-values",
        )
        m16_w1_8w = _c(
            "m16_w1_8w",
            BvtM16W1Fused8WarpKernel(
                hidden=hidden,
                inter=intermediate,
                apply_h128=apply_h128_mid,
                activation=activation,
                clamp_scale=clamp_scale,
                lut_entries=lut_entries,
                per_rate_lut=per_rate_lut,
                sign_xor_mode=w1_xor,
                tile_layout=tile_layout,
                use_noalloc=use_noalloc,
                use_pdl=use_pdl,
                max_rregcount=128,
                rate_s_bits_packed=rate_s_bits_packed,
                allow_dual2=d2_w1,
                allow_dual2_hi=d2_hi_w1,
            ),
            14,
            1,
            (
                hidden,
                intermediate,
                apply_h128_mid,
                str(activation),
                float(clamp_scale),
                *w1_codec_key,
                use_noalloc,
                use_pdl,
            ),
            ptxas_extra=(
                "-O2"
                if (
                    str(tile_layout) == "hyb_n32k64"
                    and (
                        w1_xor == "pair_msb_swap"
                        or (int(intermediate) & (int(intermediate) - 1)) != 0
                    )
                )
                else ""
            ),
        )
        m16_w1_4w = _c(
            "m16_w1_4w",
            BvtM16W1Fused4WarpKernel(
                hidden=hidden,
                inter=intermediate,
                apply_h128=apply_h128_mid,
                gated=gated,
                activation=activation,
                clamp_scale=clamp_scale,
                lut_entries=lut_entries,
                per_rate_lut=per_rate_lut,
                sign_xor_mode=w1_xor,
                tile_layout=tile_layout,
                use_noalloc=use_noalloc,
                use_pdl=use_pdl,
                max_rregcount=(168 if str(tile_layout) == "hyb_n32k64" else 128),
                rate_s_bits_packed=rate_s_bits_packed,
                allow_dual2=d2_w1,
                allow_dual2_hi=d2_hi_w1,
            ),
            14,
            1,
            (
                hidden,
                intermediate,
                apply_h128_mid,
                *act_key,
                *w1_codec_key,
                use_noalloc,
                use_pdl,
            ),
            ptxas_extra=(
                "-O2"
                if (
                    str(tile_layout) == "hyb_n32k64"
                    and (w1_xor == "pair_msb_swap" or (int(intermediate) % 128) != 0)
                )
                else ""
            ),
        )
        eff_m16_w2_regs = (
            max(int(m16_w2_max_regs), 128)
            if str(tile_layout) == "hyb_n32k64"
            else int(m16_w2_max_regs)
        )
        m16_w2 = _c(
            "m16_w2",
            BvtM16W2Kernel(
                hidden=hidden,
                inter=intermediate,
                out_is_fp16=True,
                lut_entries=w2_lut_n,
                per_rate_lut=w2_prl,
                sign_xor_mode=w2_xor,
                tile_layout=tile_layout,
                use_noalloc=use_noalloc,
                use_pdl=use_pdl,
                max_rregcount=eff_m16_w2_regs,
                rate_s_bits_packed=rate_s_bits_packed,
                allow_dual2=d2_w2,
                allow_dual2_hi=d2_hi_w2,
            ),
            13,
            1,
            (
                hidden,
                intermediate,
                *w2_codec_key,
                eff_m16_w2_regs,
                use_noalloc,
                use_pdl,
            ),
            ptxas_extra=(
                "-O2"
                if (
                    str(tile_layout) == "hyb_n32k64"
                    and (w2_xor != "pair_msb_swap" or d2_hi_w2)
                )
                else ""
            ),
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
            (experts, topk, hidden, use_pdl),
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
            (experts, topk, hidden, use_pdl),
        )

        progs = [
            prep_a,
            route_grp_16,
            route_grp_16_zero,
            dec_w1_n16,
            dec_w2_64,
            dec_w2_32,
            m16_w1_8w,
            m16_w1_4w,
            m16_w2,
            reduce_topk,
            reduce_topk_accum,
        ]
        route_grp_128 = None
        ws_fc1 = None
        ws_fc2 = None
        zero_f32 = None
        zero_bf16 = None
        cast_f32 = None
        cast_f32_accum = None
        if need_prefill:
            route_grp_128 = _c(
                "route_grp_128",
                Bvt32RouteGroupKernel(
                    experts=experts,
                    topk=topk,
                    hidden=hidden,
                    tile_m_shift=7,
                    zero_invalid_routes=False,
                    route_is_fp16=True,
                    use_pdl=use_pdl,
                ),
                9,
                1,
                (experts, topk, hidden, use_pdl),
            )
            ws_fc1 = _c(
                "ws_fc1",
                BvtWsFc1M128SiluKernel(
                    hidden=hidden,
                    inter=intermediate,
                    apply_h128=apply_h128_mid,
                    gated=gated,
                    activation=activation,
                    clamp_scale=clamp_scale,
                    lut_entries=lut_entries,
                    per_rate_lut=per_rate_lut,
                    sign_xor_mode=w1_xor,
                    tile_layout=tile_layout,
                    use_noalloc=use_noalloc,
                    use_pdl=use_pdl,
                    rate_s_bits_packed=rate_s_bits_packed,
                    allow_dual2=d2_w1,
                    allow_dual2_hi=d2_hi_w1,
                ),
                14,
                1,
                (
                    hidden,
                    intermediate,
                    apply_h128_mid,
                    *act_key,
                    *w1_codec_key,
                    use_noalloc,
                    use_pdl,
                ),
                ptxas_extra=(
                    ("--register-usage-level=2" if int(lut_entries) >= 4096 else "-O2")
                    if (
                        str(tile_layout) == "hyb_n32k64"
                        and (
                            w1_xor == "pair_msb_swap" or (int(intermediate) % 128) != 0
                        )
                    )
                    else ""
                ),
            )
            use_direct_bf16_atomic = not bool(route_out_fp16)
            ws_fc2 = _c(
                "ws_fc2",
                BvtWsFc2M128Kernel(
                    hidden=hidden,
                    inter=intermediate,
                    topk=topk,
                    lut_entries=w2_lut_n,
                    per_rate_lut=w2_prl,
                    sign_xor_mode=w2_xor,
                    tile_layout=tile_layout,
                    use_noalloc=use_noalloc,
                    use_pdl=use_pdl,
                    rate_s_bits_packed=rate_s_bits_packed,
                    route_out_fp16=route_out_fp16,
                    direct_bf16_atomic=use_direct_bf16_atomic,
                    allow_dual2=d2_w2,
                    allow_dual2_hi=d2_hi_w2,
                ),
                14,
                1,
                (
                    hidden,
                    intermediate,
                    topk,
                    *w2_codec_key,
                    use_noalloc,
                    use_pdl,
                    bool(route_out_fp16),
                    bool(use_direct_bf16_atomic),
                ),
            )
            zero_f32 = _c(
                "zero_f32",
                BvtZeroF32Kernel(hidden=hidden, use_pdl=use_pdl),
                1,
                2,
                (hidden, use_pdl),
            )
            zero_bf16 = _c(
                "zero_bf16",
                BvtZeroBf16Kernel(hidden=hidden, use_pdl=use_pdl),
                1,
                2,
                (hidden, use_pdl),
            )
            cast_f32 = _c(
                "cast_f32",
                BvtCastF32ToBf16Kernel(
                    hidden=hidden,
                    accumulate_output=False,
                    use_pdl=use_pdl,
                ),
                2,
                2,
                (hidden, use_pdl),
            )
            cast_f32_accum = _c(
                "cast_f32_accum",
                BvtCastF32ToBf16Kernel(
                    hidden=hidden,
                    accumulate_output=True,
                    use_pdl=use_pdl,
                ),
                2,
                2,
                (hidden, use_pdl),
            )
            progs.extend(
                [
                    route_grp_128,
                    ws_fc1,
                    ws_fc2,
                    zero_f32,
                    zero_bf16,
                    cast_f32,
                    cast_f32_accum,
                ]
            )

    mask_inactive = None
    if external_stream_pool:
        mask_inactive = compile_bvt_mask_inactive_program(
            experts, use_pdl, ordinal=dev_idx
        )
        progs.append(mask_inactive)

    bundle = BvtCompiledPrograms(
        prep_a=prep_a,
        route_grp_16=route_grp_16,
        route_grp_16_zero=route_grp_16_zero,
        route_grp_128=route_grp_128,
        dec_w1_n8=dec_w1_n8,
        dec_w1_n16=dec_w1_n16,
        dec_w1_n16_reuse=dec_w1_n16_reuse,
        dec_w1_n16_splitk=dec_w1_n16_splitk,
        dec_w1_splitk_reduce=dec_w1_splitk_reduce,
        dec_w2_64=dec_w2_64,
        dec_w2_32=dec_w2_32,
        m16_w1_8w=m16_w1_8w,
        m16_w1_4w=m16_w1_4w,
        m16_w2=m16_w2,
        ws_fc1=ws_fc1,
        ws_fc2=ws_fc2,
        zero_f32=zero_f32,
        zero_bf16=zero_bf16,
        cast_f32=cast_f32,
        cast_f32_accum=cast_f32_accum,
        reduce_topk=reduce_topk,
        reduce_topk_accum=reduce_topk_accum,
        mask_inactive=mask_inactive,
    )
    if dec_w1_n8 is not None:
        progs.append(dec_w1_n8)
    if dec_w1_n16_reuse is not None:
        progs.append(dec_w1_n16_reuse)
    if dec_w1_n16_splitk is not None:
        progs.extend([dec_w1_n16_splitk, dec_w1_splitk_reduce])
    return attach_programs(bundle, *progs)


def _bvt_bundle_key(spec: BvtProgramSpec, ordinal: int) -> tuple:
    w1_xor = str(
        spec.sign_xor_mode if spec.w1_sign_xor_mode is None else spec.w1_sign_xor_mode
    )
    w2_xor = str(
        spec.sign_xor_mode if spec.w2_sign_xor_mode is None else spec.w2_sign_xor_mode
    )
    w2_lut_n = int(
        spec.lut_entries if spec.w2_lut_entries is None else spec.w2_lut_entries
    )
    w2_prl = bool(
        spec.per_rate_lut if spec.w2_per_rate_lut is None else spec.w2_per_rate_lut
    )
    d2_w1, d2_hi_w1 = _resolve_allow_dual2(
        spec.tile_layout,
        w1_xor,
        int(spec.lut_entries),
        spec.allow_dual2_w1,
        spec.allow_dual2_hi_w1,
    )
    d2_w2, d2_hi_w2 = _resolve_allow_dual2(
        spec.tile_layout,
        w2_xor,
        w2_lut_n,
        spec.allow_dual2_w2,
        spec.allow_dual2_hi_w2,
    )
    return (
        int(ordinal),
        spec.experts,
        spec.hidden,
        spec.intermediate,
        spec.topk,
        spec.apply_h128_in,
        spec.apply_h128_mid,
        bool(spec.gated),
        str(spec.activation),
        float(spec.clamp_scale),
        int(spec.lut_entries),
        bool(spec.per_rate_lut),
        str(spec.sign_xor_mode),
        w1_xor,
        w2_xor,
        w2_lut_n,
        w2_prl,
        bool(d2_w1),
        bool(d2_w2),
        bool(d2_hi_w1),
        bool(d2_hi_w2),
        str(spec.tile_layout),
        int(spec.rate_s_bits_packed),
        bool(spec.use_pdl),
        bool(spec.use_noalloc),
        bool(spec.dec_w1_pre_expand_x),
        int(spec.m16_w2_max_regs),
        bool(spec.route_out_fp16),
        bool(spec.external_stream_pool),
    )


def _needs_full_route_out(route_out_fp16: bool, arm: str) -> bool:
    return bool(route_out_fp16) or (arm in ("m16_8w", "m16_4w"))


def compile_bvt_programs(
    spec: BvtProgramSpec,
    tokens: int,
    ordinal: int = 0,
    *,
    force_prefill: bool = False,
) -> BvtCompiledPrograms:
    need_prefill = (
        bool(force_prefill)
        or (spec.arm in ("ws_fp16", "ws_f32"))
        or (spec.arm == "auto" and int(tokens) > int(spec.regime1_max_m))
    )
    return _compile_bvt_bundle(
        spec.experts,
        spec.hidden,
        spec.intermediate,
        spec.topk,
        spec.apply_h128_in,
        spec.apply_h128_mid,
        spec.gated,
        spec.activation,
        spec.clamp_scale,
        spec.lut_entries,
        spec.per_rate_lut,
        spec.sign_xor_mode,
        spec.tile_layout,
        spec.rate_s_bits_packed,
        spec.use_pdl,
        spec.use_noalloc,
        spec.dec_w1_pre_expand_x,
        spec.m16_w2_max_regs,
        need_prefill=need_prefill,
        ordinal=int(ordinal),
        route_out_fp16=bool(spec.route_out_fp16),
        external_stream_pool=bool(spec.external_stream_pool),
        w1_sign_xor_mode=spec.w1_sign_xor_mode,
        w2_sign_xor_mode=spec.w2_sign_xor_mode,
        w2_lut_entries=spec.w2_lut_entries,
        w2_per_rate_lut=spec.w2_per_rate_lut,
        allow_dual2_w1=spec.allow_dual2_w1,
        allow_dual2_w2=spec.allow_dual2_w2,
        allow_dual2_hi_w1=spec.allow_dual2_hi_w1,
        allow_dual2_hi_w2=spec.allow_dual2_hi_w2,
    )


def compile_bvt_multi_atom_programs(
    spec: BvtProgramSpec,
    tokens: int,
    ordinal: int = 0,
    *,
    force_prefill: bool = False,
) -> BvtMultiAtomCompiledPrograms:
    """Compile fused dual-atom decode kernel plus single-atom fallback/prefill bundle."""
    atom_progs = compile_bvt_programs(
        spec,
        int(tokens),
        int(ordinal),
        force_prefill=force_prefill,
    )
    dual_prog = None
    target_ctas = 1
    progs_to_attach: list[Any] = [atom_progs]
    if (
        int(spec.num_atoms) == 2
        and str(spec.tile_layout) == "hyb_n32k64"
        and spec.arm in ("auto", "dec_n16")
        and (
            spec.w1_sign_xor_mode is None or spec.w1_sign_xor_mode == spec.sign_xor_mode
        )
        and (
            spec.w2_sign_xor_mode is None or spec.w2_sign_xor_mode == spec.sign_xor_mode
        )
        and (
            spec.w2_lut_entries is None
            or int(spec.w2_lut_entries) == int(spec.lut_entries)
        )
        and (
            spec.w2_per_rate_lut is None
            or bool(spec.w2_per_rate_lut) == bool(spec.per_rate_lut)
        )
        and not bool(spec.allow_dual2_w1)
        and not bool(spec.allow_dual2_w2)
        and not bool(spec.allow_dual2_hi_w1)
        and not bool(spec.allow_dual2_hi_w2)
    ):
        dual_prog, target_ctas = compile_bvt_dual_atom_program(
            spec.experts,
            spec.topk,
            spec.hidden,
            spec.intermediate,
            spec.apply_h128_in,
            spec.apply_h128_mid,
            spec.gated,
            spec.activation,
            spec.clamp_scale,
            spec.lut_entries,
            spec.per_rate_lut,
            spec.sign_xor_mode,
            spec.use_noalloc,
            spec.use_pdl,
            spec.rate_s_bits_packed,
            ordinal=int(ordinal),
        )
        progs_to_attach.append(dual_prog)
    bundle = BvtMultiAtomCompiledPrograms(
        atom_programs=atom_progs,
        dual_atom_decode=dual_prog,
        dual_atom_target_ctas_per_sm=int(target_ctas),
    )
    return attach_programs(bundle, *progs_to_attach)


def _bvt_scratch_layout(
    E: int,
    H: int,
    I: int,
    topk: int,
    tokens: int,
    *,
    regime1_max_m: int = 1024,
    route_out_fp16: bool = False,
    arm: str = "auto",
    include_masked_ids: bool = False,
) -> tuple[dict[str, tuple[int, int]], int]:
    M = max(1, int(tokens))
    R = M * topk
    max_tiles = E + R
    r_dec = min(R, 128)
    offsets: dict[str, tuple[int, int]] = {}
    cur = 0

    def _align_up(n: int) -> int:
        return (int(n) + BVT32_ARENA_ALIGNMENT - 1) & ~(BVT32_ARENA_ALIGNMENT - 1)

    def alloc(name: str, nbytes: int) -> None:
        nonlocal cur
        offsets[name] = (cur, int(nbytes))
        cur = _align_up(cur + max(int(nbytes), 16))

    alloc("packed_a", M * H)
    alloc("scale_flat", M * (H // 32))
    mid_base = cur
    mid_mxfp8 = _align_up(R * I) + _align_up(R * (I // 32))
    mid_dec_f16 = _align_up(r_dec * I * 2)
    offsets["d_act_raw"] = (mid_base, r_dec * I * 2)
    offsets["d_inter_a"] = (mid_base, R * I)
    offsets["d_inter_sf"] = (mid_base + _align_up(R * I), R * (I // 32))
    cur = mid_base + max(mid_mxfp8, mid_dec_f16)

    # Output union: Regime 0/1 (M <= regime1_max_m) uses FP16 per-route buffer,
    # while Regime 2 ws_f32 uses L2-resident FP32 fused scatter buffer (M*H*4, chunked
    # at 2048 tokens -> 40-48 MiB <= 96-128 MiB L2) instead of 144-480 MiB route_output.
    # Explicit arm="ws_f32" never executes Regime 0/1 or writes route_output on any
    # chunk, so sizing ro_nb=0 avoids reserving an unused 144+ MiB FP16 route buffer
    # on large-(H*topk) models (e.g., H=6144, topk=12 at M=1024/2048).
    needs_full_route_out = _needs_full_route_out(route_out_fp16, arm)
    if arm == "ws_f32" and not route_out_fp16:
        ro_tokens = 0
    elif needs_full_route_out:
        ro_tokens = M
    else:
        ro_tokens = min(M, max(1, int(regime1_max_m)))
    ro_nb = ro_tokens * topk * H * 2
    acc_nb = M * H * 4
    out_base = cur
    offsets["route_output"] = (out_base, ro_nb)
    offsets["d_accum_f32"] = (out_base, acc_nb)
    cur = _align_up(out_base + max(ro_nb, acc_nb))

    alloc("d_sorted_tok", R * 4)
    alloc("d_sorted_route", R * 4)
    alloc("d_tile_eid", max_tiles * 4)
    alloc("d_tile_off", max_tiles * 4)
    alloc("d_tile_cnt", max_tiles * 4)
    alloc("d_meta", 16 * 4)
    alloc("d_w1_splitk", min(R, 48) * 4 * 2 * I * 4)
    if include_masked_ids:
        alloc("d_masked_ids", R * 4)
    return offsets, max(cur, BVT32_ARENA_ALIGNMENT)


def bvt_capacity_scratch_nbytes(spec: BvtProgramSpec, tokens: int) -> int:
    chunk_cap = bvt_chunk_tokens(
        regime1_max_m=spec.regime1_max_m,
        route_out_fp16=spec.route_out_fp16,
        deterministic_prefill=spec.deterministic_prefill,
        arm=spec.arm,
        experts=spec.experts,
        hidden=spec.hidden,
        intermediate=spec.intermediate,
        gated=spec.gated,
    )
    eff = min(max(1, int(tokens)), chunk_cap)
    single_nb = _bvt_scratch_layout(
        spec.experts,
        spec.hidden,
        spec.intermediate,
        spec.topk,
        eff,
        regime1_max_m=spec.regime1_max_m,
        route_out_fp16=spec.route_out_fp16,
        arm=spec.arm,
        include_masked_ids=bool(getattr(spec, "external_stream_pool", False)),
    )[1]
    if int(getattr(spec, "num_atoms", 1)) > 1:
        dual_m = min(
            max(1, int(tokens)),
            int(getattr(spec, "dual_atom_max_m", BVT_DUAL_ATOM_MAX_TOKENS)),
        )
        dual_nb = _bvt_dual_atom_scratch_layout(
            spec.experts,
            spec.hidden,
            spec.intermediate,
            spec.topk,
            dual_m,
        )[1]
        multi_route_nb = 0
        if spec.arm not in ("ws_fp16", "ws_f32"):
            ro_m = (
                eff
                if _needs_full_route_out(spec.route_out_fp16, spec.arm)
                else min(eff, max(1, int(spec.regime1_max_m)))
            )
            ro_single_nb = _bvt_scratch_layout(
                spec.experts,
                spec.hidden,
                spec.intermediate,
                spec.topk,
                ro_m,
                regime1_max_m=spec.regime1_max_m,
                route_out_fp16=spec.route_out_fp16,
                arm=spec.arm,
                include_masked_ids=bool(getattr(spec, "external_stream_pool", False)),
            )[1]
            acc_off = (ro_single_nb + BVT32_ARENA_ALIGNMENT - 1) & ~(
                BVT32_ARENA_ALIGNMENT - 1
            )
            multi_route_nb = acc_off + ro_m * spec.topk * spec.hidden * 2
        return max(single_nb, dual_nb, multi_route_nb)
    return single_nb


class BvtNativeTPMoE:
    """100% Pure-CuTeDSL SM120 BVT v3.3 PAIR8K Routed MoE Runtime."""

    is_v9_e2m1: bool = True
    is_bvt32: bool = True
    is_bvt_pair8k: bool = True
    full_coupled: bool = True
    # Regimes 0 and 1 (M <= regime1_max_m, including all persistent_decode calls) are bitwise
    # deterministic; Regime 2 (M > regime1_max_m) uses FP32 atomic scatter unless
    # deterministic_prefill=True is requested.
    deterministic_output: bool = True
    activation = "silu"
    swiglu_clamp_after_silu = False
    codebook = "bvt-pair8k-e4m3"
    alphabet = "e4m3"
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
        gated: bool | None = None,
        activation: str | None = None,
        swiglu_limit: float = 10.0,
        sign_xor_mode: str | None = None,
        w1_sign_xor_mode: str | None = None,
        w2_sign_xor_mode: str | None = None,
        w2_codebook_lut_u16: torch.Tensor | np.ndarray | None = None,
        tile_layout: str | None = None,
        use_pdl: bool = True,
        use_noalloc: bool | None = None,
        dec_w1_pre_expand_x: bool = False,
        m16_w2_ctas_per_sm: int = 6,
        m16_w2_max_regs: int = 80,
        regime0_max_r: int = 48,
        regime1_max_m: int = 1024,
        m16_w1_4w_min_m: int | None = None,
        deterministic_prefill: bool = False,
        route_out_fp16: bool | None = None,
        external_stream_pool: bool = False,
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
        meta_act = (
            str(metadata["activation"]).strip().lower()
            if "activation" in metadata and str(metadata["activation"]).strip()
            else None
        )
        arg_act = str(activation).strip().lower() if activation is not None else None
        if meta_act is not None and arg_act is not None and meta_act != arg_act:
            raise ValueError(
                f"BvtNativeTPMoE activation conflict: metadata={meta_act!r} != arg={arg_act!r}"
            )
        self.activation = arg_act or meta_act or "silu"
        if gated is not None:
            self.gated = bool(gated)
        elif "gated" in metadata:
            self.gated = str(metadata["gated"]).strip().lower() not in (
                "0",
                "false",
                "no",
            )
        elif self.activation == "clamped_relu2":
            self.gated = False
        else:
            w1s = tensors["w1_row_scales"]
            self.gated = int(w1s.shape[-1]) != int(intermediate)
        if self.activation not in SUPPORTED_ACTIVATIONS:
            extra = (
                " (ungated 'relu2' is not supported on Bvt's 2*I gated W1 path; use 'gated_relu2')"
                if self.activation == "relu2"
                else ""
            )
            raise ValueError(
                f"BvtNativeTPMoE supports activation in {sorted(SUPPORTED_ACTIVATIONS)}; "
                f"got {self.activation!r}{extra}"
            )
        self.swiglu_limit = float(swiglu_limit)
        if not math.isfinite(self.swiglu_limit) or self.swiglu_limit < 0.0:
            raise ValueError(
                f"BvtNativeTPMoE requires finite swiglu_limit >= 0.0; got {self.swiglu_limit}"
            )
        self.clamp_scale = self.swiglu_limit
        if not (1 <= self.experts <= 512):
            raise ValueError(
                f"BvtNativeTPMoE requires 1 <= experts <= 512, got {self.experts}"
            )
        if not (512 <= self.hidden <= 8192 and self.hidden % 128 == 0):
            raise ValueError(
                f"BvtNativeTPMoE requires 512 <= hidden <= 8192 and hidden % 128 == 0, got {self.hidden}"
            )
        if not (128 <= self.intermediate <= 4096 and self.intermediate % 64 == 0):
            raise ValueError(
                "BvtNativeTPMoE requires 128 <= intermediate <= 4096 and "
                f"intermediate % 64 == 0, got {self.intermediate}"
            )
        if not (1 <= self.topk <= self.experts):
            raise ValueError(
                f"BvtNativeTPMoE requires 1 <= topk <= experts ({self.experts}), got {self.topk}"
            )
        codec_contract = str(
            metadata.get("codec_contract", CODEC_CONTRACT_PAIR_E4M3_V1)
        ).strip()
        if codec_contract != CODEC_CONTRACT_PAIR_E4M3_V1:
            raise ValueError(
                f"Unsupported codec_contract={codec_contract!r}; expected {CODEC_CONTRACT_PAIR_E4M3_V1!r}"
            )
        self.codec_contract = codec_contract
        if int(regime1_max_m) < 128:
            raise ValueError(
                f"BvtNativeTPMoE requires regime1_max_m >= 128, got {regime1_max_m}"
            )
        self.use_pdl = bool(use_pdl)
        self._init_use_noalloc = use_noalloc
        self.dec_w1_pre_expand_x = bool(dec_w1_pre_expand_x)
        self.m16_w2_ctas_per_sm = int(m16_w2_ctas_per_sm)
        self.m16_w2_max_regs = int(m16_w2_max_regs)
        self.regime0_max_r = int(regime0_max_r)
        if not (0 <= self.regime0_max_r <= 128):
            raise ValueError(
                f"BvtNativeTPMoE requires 0 <= regime0_max_r <= 128, got {self.regime0_max_r}"
            )
        self.regime1_max_m = int(regime1_max_m)
        self._init_m16_w1_4w_min_m = m16_w1_4w_min_m
        self.deterministic_prefill = bool(deterministic_prefill)
        if self.device.type == "cuda":
            self.n_sms = int(get_visible_sm_count(self.device))
            self._device_cc: tuple[int, int] | None = tuple(
                int(v) for v in torch.cuda.get_device_capability(self.device)
            )
        else:
            try:
                self.n_sms = int(get_visible_sm_count(self.device))
            except Exception:
                self.n_sms = 188
            self._device_cc = None
        l2_bytes = (
            int(torch.cuda.get_device_properties(self.device).L2_cache_size)
            if self.device.type == "cuda"
            else 0
        )
        self.route_out_fp16 = (
            (l2_bytes > 0 and l2_bytes <= 32 * 1024 * 1024)
            if route_out_fp16 is None
            else bool(route_out_fp16)
        )
        self.apply_h128_in = bool(int(metadata.get("apply_h128_in", "1")))
        self.apply_h128_mid = bool(int(metadata.get("apply_h128_mid", "1")))
        self.w2_output_h512_fused = bool(int(metadata.get("w2_output_h512_fused", "0")))
        if self.w2_output_h512_fused:
            raise ValueError(
                "BvtNativeTPMoE does not support w2_output_h512_fused=True; "
                "output H512 fusion is not implemented in bvt W2 kernels"
            )
        self.sidecar_manifest_sha256: str = ""

        self.external_stream_pool = bool(external_stream_pool)
        dev = self.device
        if self.external_stream_pool:
            w1c_raw = tensors.get("w1_codes")
            w2c_raw = tensors.get("w2_codes")
            if w1c_raw is None:
                self.w1_codes = torch.zeros((16,), dtype=torch.uint8, device=dev)
            else:
                self.w1_codes = (
                    w1c_raw.to(device=dev, dtype=torch.uint8).contiguous().reshape(-1)
                )
                if self.w1_codes.numel() < 16 or (self.w1_codes.numel() % 2) != 0:
                    self.w1_codes = torch.zeros((16,), dtype=torch.uint8, device=dev)
            if w2c_raw is None:
                self.w2_codes = self.w1_codes
            else:
                self.w2_codes = (
                    w2c_raw.to(device=dev, dtype=torch.uint8).contiguous().reshape(-1)
                )
                if self.w2_codes.numel() < 16 or (self.w2_codes.numel() % 2) != 0:
                    self.w2_codes = self.w1_codes
            w1o_raw = tensors.get("w1_expert_offsets")
            w2o_raw = tensors.get("w2_expert_offsets")
            self.w1_expert_offsets = (
                torch.full((self.experts,), -1, dtype=torch.int64, device=dev)
                if w1o_raw is None
                else w1o_raw.to(device=dev, dtype=torch.int64).contiguous()
            )
            self.w2_expert_offsets = (
                torch.full((self.experts,), -1, dtype=torch.int64, device=dev)
                if w2o_raw is None
                else w2o_raw.to(device=dev, dtype=torch.int64).contiguous()
            )
        else:
            self.w1_codes = (
                tensors["w1_codes"].to(device=dev, dtype=torch.uint8).contiguous()
            )
            self.w1_expert_offsets = (
                tensors["w1_expert_offsets"]
                .to(device=dev, dtype=torch.int64)
                .contiguous()
            )
            self.w2_codes = (
                tensors["w2_codes"].to(device=dev, dtype=torch.uint8).contiguous()
            )
            self.w2_expert_offsets = (
                tensors["w2_expert_offsets"]
                .to(device=dev, dtype=torch.int64)
                .contiguous()
            )
        if tuple(self.w1_expert_offsets.shape) != (self.experts,):
            raise ValueError(
                f"w1_expert_offsets must have shape ({self.experts},), "
                f"got {tuple(self.w1_expert_offsets.shape)}"
            )
        if tuple(self.w2_expert_offsets.shape) != (self.experts,):
            raise ValueError(
                f"w2_expert_offsets must have shape ({self.experts},), "
                f"got {tuple(self.w2_expert_offsets.shape)}"
            )
        self.w1_expert_rates = (
            tensors["w1_expert_rates"].to(device=dev, dtype=torch.uint8).contiguous()
        )
        self.w1_row_scales = (
            tensors["w1_row_scales"].to(device=dev, dtype=torch.float16).contiguous()
        )
        self.w2_expert_rates = (
            tensors["w2_expert_rates"].to(device=dev, dtype=torch.uint8).contiguous()
        )
        self.w2_row_scales = (
            tensors["w2_row_scales"].to(device=dev, dtype=torch.float16).contiguous()
        )

        lut_meta: dict[str, object] = {}
        if "lut" in metadata:
            raw_lut_meta = metadata["lut"]
            if isinstance(raw_lut_meta, Mapping):
                lut_meta = dict(raw_lut_meta)
            elif isinstance(raw_lut_meta, str):
                if raw_lut_meta.strip():
                    try:
                        parsed = json.loads(raw_lut_meta)
                    except json.JSONDecodeError as exc:
                        raise ValueError(
                            f"Invalid JSON in metadata['lut']: {exc}"
                        ) from exc
                    if not isinstance(parsed, Mapping):
                        raise ValueError(
                            f"metadata['lut'] JSON must decode to a mapping; got {type(parsed).__name__}"
                        )
                    lut_meta = dict(parsed)
            elif raw_lut_meta is not None:
                raise ValueError(
                    f"metadata['lut'] must be a mapping or JSON object string; got {type(raw_lut_meta).__name__}"
                )

        default_xor_meta = lut_meta.get("sign_xor_mode", metadata.get("sign_xor_mode"))
        resolved_xor = (
            (
                sign_xor_mode
                if sign_xor_mode is not None
                else (
                    str(default_xor_meta)
                    if default_xor_meta is not None and str(default_xor_meta).strip()
                    else (
                        w1_sign_xor_mode if w1_sign_xor_mode is not None else "pair_msb"
                    )
                )
            )
            .strip()
            .lower()
        )
        raw_w1_xor = (
            w1_sign_xor_mode
            if w1_sign_xor_mode is not None
            else metadata.get(
                "w1_sign_xor_mode",
                lut_meta.get("w1_sign_xor_mode", resolved_xor),
            )
        )
        raw_w2_xor = (
            w2_sign_xor_mode
            if w2_sign_xor_mode is not None
            else metadata.get(
                "w2_sign_xor_mode",
                lut_meta.get("w2_sign_xor_mode", resolved_xor),
            )
        )
        resolved_w1_xor = str(raw_w1_xor).strip().lower()
        resolved_w2_xor = str(raw_w2_xor).strip().lower()
        for label, mode in (
            ("sign_xor_mode", resolved_xor),
            ("w1_sign_xor_mode", resolved_w1_xor),
            ("w2_sign_xor_mode", resolved_w2_xor),
        ):
            if mode not in SIGN_XOR_MODES:
                raise ValueError(
                    f"Unsupported {label}={mode!r}; expected one of {sorted(SIGN_XOR_MODES)}"
                )
        self.sign_xor_mode = resolved_xor
        self.w1_sign_xor_mode = resolved_w1_xor
        self.w2_sign_xor_mode = resolved_w2_xor

        self.tile_layout = str(
            tile_layout
            if tile_layout is not None
            else metadata.get("tile_layout", "n16k128")
        ).strip()
        if self.tile_layout not in TILE_LAYOUTS:
            raise ValueError(
                f"Unsupported tile_layout={self.tile_layout!r}; expected one of {sorted(TILE_LAYOUTS)}"
            )
        self.use_noalloc = (
            (self.tile_layout == "hyb_n32k64")
            if self._init_use_noalloc is None
            else bool(self._init_use_noalloc)
        )
        self.m16_w1_4w_min_m = (
            (48 if self.tile_layout == "hyb_n32k64" else 32)
            if self._init_m16_w1_4w_min_m is None
            else int(self._init_m16_w1_4w_min_m)
        )
        if self.m16_w1_4w_min_m < 0:
            raise ValueError(
                f"BvtNativeTPMoE requires m16_w1_4w_min_m >= 0, got {self.m16_w1_4w_min_m}"
            )
        if self.tile_layout != "hyb_n32k64" and (self.intermediate % 128) != 0:
            raise ValueError(
                f"tile_layout={self.tile_layout!r} requires intermediate % 128 == 0, got {self.intermediate}"
            )
        if self.tile_layout == "hyb_n32k64":
            for label, mode in (
                ("w1_sign_xor_mode", self.w1_sign_xor_mode),
                ("w2_sign_xor_mode", self.w2_sign_xor_mode),
            ):
                if mode not in ("hash_msb_d2", "pair_msb_swap"):
                    raise ValueError(
                        f"tile_layout='hyb_n32k64' requires explicit {label} in ('hash_msb_d2', 'pair_msb_swap'); "
                        f"got {mode!r} (do NOT overload 'pair_msb')"
                    )
        self.rate_s_bits = N32K64_RATE_SBITS_FLAGSHIP
        self.rate_s_bits_packed = N32K64_DEFAULT_SBITS_PACKED
        if self.tile_layout == "hyb_n32k64":

            def _parse_int_seq(key: str):
                raw = metadata.get(key)
                if raw is None or (isinstance(raw, str) and not raw.strip()):
                    return None
                if isinstance(raw, str):
                    txt = raw.strip()
                    if txt.startswith("["):
                        val = json.loads(txt)
                    else:
                        val = [int(x.strip()) for x in txt.split(",") if x.strip()]
                else:
                    val = raw
                if not isinstance(val, (list, tuple)):
                    raise ValueError(
                        f"metadata[{key!r}] must be a list/tuple of ints; got {val!r}"
                    )
                return tuple(int(x) for x in val)

            hdr_rate_ids = _parse_int_seq("rate_ids")
            if hdr_rate_ids is not None and hdr_rate_ids != (0, 1, 3, 5, 6, 7):
                raise ValueError(
                    f"tile_layout='hyb_n32k64' requires rate_ids=(0, 1, 3, 5, 6, 7); got {hdr_rate_ids}"
                )
            hdr_k_step = _parse_int_seq("rate_k_step")
            if hdr_k_step is not None and hdr_k_step != (3, 4, 5, 6, 7, 8):
                raise ValueError(
                    f"tile_layout='hyb_n32k64' requires rate_k_step=(3, 4, 5, 6, 7, 8); got {hdr_k_step}"
                )
            hdr_s_bits = _parse_int_seq("rate_s_bits")
            self.rate_s_bits = (
                tuple(hdr_s_bits)
                if hdr_s_bits is not None
                else N32K64_RATE_SBITS_FLAGSHIP
            )
            self.rate_s_bits_packed = pack_n32k64_rate_sbits(self.rate_s_bits)
        w1_mode_allows_dual2 = (self.w1_sign_xor_mode == "hyb_octant_dual2") or (
            self.tile_layout in ("hyb_4x32", "hyb_n32k64")
            and self.w1_sign_xor_mode == "pair_msb_swap"
        )
        w2_mode_allows_dual2 = (self.w2_sign_xor_mode == "hyb_octant_dual2") or (
            self.tile_layout in ("hyb_4x32", "hyb_n32k64")
            and self.w2_sign_xor_mode == "pair_msb_swap"
        )
        w1_rates = validate_pair8k_expert_rates(
            self.w1_expert_rates,
            label="w1_expert_rates",
            allow_dual2=w1_mode_allows_dual2,
        )
        w2_rates = validate_pair8k_expert_rates(
            self.w2_expert_rates,
            label="w2_expert_rates",
            allow_dual2=w2_mode_allows_dual2,
        )
        active_rates = tuple(sorted(set(w1_rates) | set(w2_rates)))
        self.allow_dual2_w1 = any(r in DUAL2_RATE_IDS for r in w1_rates)
        self.allow_dual2_hi_w1 = any(r in DUAL2_HI_RATE_IDS for r in w1_rates)
        self.allow_dual2_w2 = any(r in DUAL2_RATE_IDS for r in w2_rates)
        self.allow_dual2_hi_w2 = any(r in DUAL2_HI_RATE_IDS for r in w2_rates)

        lut_tensor_name = str(lut_meta.get("tensor_name", "")).strip()
        lut_raw = None
        for cand in (
            lut_tensor_name,
            "codebook_lut_u16",
            "pair8k_lut_u16",
            "codebook_lut_u8",
            "pair8k_lut_u8",
        ):
            if cand and cand in tensors:
                lut_raw = tensors[cand]
                break
        if lut_raw is None:
            lut_raw = build_canonical_pair8k_u16().copy()

        w2_lut_raw = w2_codebook_lut_u16
        if w2_lut_raw is None:
            for cand in (
                "w2_codebook_lut_u16",
                "w2_pair8k_lut_u16",
                "w2_codebook_lut_u8",
                "w2_pair8k_lut_u8",
            ):
                if cand in tensors:
                    w2_lut_raw = tensors[cand]
                    break

        w1_lut_active_rates = w1_rates if w2_lut_raw is not None else active_rates
        lut_2d, num_luts, lut_entries = validate_codebook_lut_u16(
            lut_raw, active_rate_ids=w1_lut_active_rates
        )
        if "lut_entries" in lut_meta and int(lut_meta["lut_entries"]) != lut_entries:
            raise ValueError(
                f"metadata lut.lut_entries={lut_meta['lut_entries']} != tensor lut_entries={lut_entries}"
            )
        if "num_luts" in lut_meta and int(lut_meta["num_luts"]) != num_luts:
            raise ValueError(
                f"metadata lut.num_luts={lut_meta['num_luts']} != tensor num_luts={num_luts}"
            )
        self.lut_entries = int(lut_entries)
        self.num_luts = int(num_luts)
        self.per_rate_lut = self.num_luts > 1
        self.codebook_lut_sha256 = codebook_lut_sha256(
            lut_2d, active_rate_ids=w1_lut_active_rates
        )
        self.pair8k_lut_sha256 = self.codebook_lut_sha256
        if "sha256" in lut_meta and str(lut_meta["sha256"]).strip():
            expected_sha = str(lut_meta["sha256"]).strip().lower()
            if expected_sha != self.codebook_lut_sha256:
                raise ValueError(
                    f"Codebook LUT SHA-256 mismatch: metadata={expected_sha}, "
                    f"tensor={self.codebook_lut_sha256}"
                )

        if self.allow_dual2_w1 and self.lut_entries < 4096:
            raise ValueError(
                f"Dual-plane rates in w1_expert_rates require w1 lut_entries >= 4096; "
                f"got {self.lut_entries}"
            )

        self.pair8k_lut_u8 = (
            torch.from_numpy(lut_2d.copy())
            .to(device=dev)
            .contiguous()
            .view(torch.uint8)
        )
        if w2_lut_raw is not None:
            w2_lut_2d, w2_num_luts, w2_lut_entries = validate_codebook_lut_u16(
                w2_lut_raw, active_rate_ids=w2_rates
            )
            self.w2_lut_entries = int(w2_lut_entries)
            self.w2_num_luts = int(w2_num_luts)
            self.w2_per_rate_lut = self.w2_num_luts > 1
            self.w2_codebook_lut_sha256 = codebook_lut_sha256(
                w2_lut_2d, active_rate_ids=w2_rates
            )
            self.w2_lut_u8 = (
                torch.from_numpy(w2_lut_2d.copy())
                .to(device=dev)
                .contiguous()
                .view(torch.uint8)
            )
            self._has_distinct_w2_lut = True
        else:
            self.w2_lut_entries = self.lut_entries
            self.w2_num_luts = self.num_luts
            self.w2_per_rate_lut = self.per_rate_lut
            self.w2_codebook_lut_sha256 = self.codebook_lut_sha256
            self.w2_lut_u8 = self.pair8k_lut_u8
            self._has_distinct_w2_lut = False
        self.w2_lut_u16 = self.w2_lut_u8.view(torch.uint16)
        self.w2_codebook_lut_u16 = self.w2_lut_u16

        if self.allow_dual2_w2 and self.w2_lut_entries < 4096:
            raise ValueError(
                f"Dual-plane rates in w2_expert_rates require w2 lut_entries >= 4096; "
                f"got {self.w2_lut_entries}"
            )

        # Enforce SM120 99 KiB SMEM ceiling derived from the exact kernel SMEM layouts.
        w1_lut_u32 = self.lut_entries // 2
        w2_lut_u32 = self.w2_lut_entries // 2
        max_smem_bytes = (
            max(
                dec_w1_n8_smem_u32(self.hidden, self.lut_entries),
                dec_w1_n16_smem_u32(
                    self.hidden, self.lut_entries, self.dec_w1_pre_expand_x
                ),
                dec_w2_smem_u32(self.intermediate, self.w2_lut_entries),
                M16_W1_4W_BASE_SMEM_U32 + w1_lut_u32,
                M16_W1_8W_BASE_SMEM_U32 + w1_lut_u32,
                M16_W2_BASE_SMEM_U32 + w2_lut_u32,
                WS_FC1_BASE_SMEM_U32 + w1_lut_u32,
                (
                    WS_FC2_1PASS_BASE_SMEM_U32
                    if self.w2_lut_entries <= 4096
                    else WS_FC2_BASE_SMEM_U32
                )
                + w2_lut_u32,
            )
            * 4
        )
        if max_smem_bytes > _SM120_MAX_SMEM_BYTES:
            raise ValueError(
                f"Bvt SMEM requirement {max_smem_bytes} B exceeds SM120 ceiling "
                f"{_SM120_MAX_SMEM_BYTES} B (hidden={self.hidden}, inter={self.intermediate}, "
                f"lut_entries={self.lut_entries}, w2_lut_entries={self.w2_lut_entries})"
            )

        self.gate_up_suh = torch.ones((self.hidden,), dtype=torch.float16, device=dev)
        self.down_svh = torch.ones((self.hidden,), dtype=torch.float16, device=dev)
        self.rate_set = tuple(PAIR8K_RATE_ID_NAMES[r] for r in active_rates)
        self._compiled_by_spec: dict[tuple, BvtCompiledPrograms] = {}
        self._static_ptrs_key: tuple[int, ...] | None = None
        self._static_ptrs: tuple | None = None
        self._scratch_ptr_cache: dict[
            tuple, tuple[dict[str, tuple[int, int]], int, dict]
        ] = {}
        self._default_launch_cache: tuple | None = None

    @property
    def program_spec(self) -> BvtProgramSpec:
        return BvtProgramSpec(
            experts=self.experts,
            hidden=self.hidden,
            intermediate=self.intermediate,
            topk=self.topk,
            apply_h128_in=self.apply_h128_in,
            apply_h128_mid=self.apply_h128_mid,
            gated=self.gated,
            activation=self.activation,
            clamp_scale=self.clamp_scale,
            lut_entries=self.lut_entries,
            per_rate_lut=self.per_rate_lut,
            sign_xor_mode=self.sign_xor_mode,
            w1_sign_xor_mode=getattr(self, "w1_sign_xor_mode", self.sign_xor_mode),
            w2_sign_xor_mode=getattr(self, "w2_sign_xor_mode", self.sign_xor_mode),
            w2_lut_entries=getattr(self, "w2_lut_entries", self.lut_entries),
            w2_per_rate_lut=getattr(self, "w2_per_rate_lut", self.per_rate_lut),
            allow_dual2_w1=getattr(self, "allow_dual2_w1", None),
            allow_dual2_w2=getattr(self, "allow_dual2_w2", None),
            allow_dual2_hi_w1=getattr(self, "allow_dual2_hi_w1", None),
            allow_dual2_hi_w2=getattr(self, "allow_dual2_hi_w2", None),
            tile_layout=self.tile_layout,
            rate_s_bits_packed=self.rate_s_bits_packed,
            use_pdl=self.use_pdl,
            use_noalloc=self.use_noalloc,
            dec_w1_pre_expand_x=self.dec_w1_pre_expand_x,
            m16_w2_ctas_per_sm=self.m16_w2_ctas_per_sm,
            m16_w2_max_regs=self.m16_w2_max_regs,
            regime0_max_r=self.regime0_max_r,
            regime1_max_m=self.regime1_max_m,
            m16_w1_4w_min_m=self.m16_w1_4w_min_m,
            route_out_fp16=self.route_out_fp16,
            deterministic_prefill=self.deterministic_prefill,
            external_stream_pool=self.external_stream_pool,
        )

    @property
    def is_external_stream_pool(self) -> bool:
        return self.external_stream_pool

    @property
    def lut_u16(self) -> torch.Tensor:
        return self.pair8k_lut_u8.view(torch.uint16)

    @property
    def hidden_size(self) -> int:
        return self.hidden

    @property
    def inter_local(self) -> int:
        return self.intermediate

    @property
    def total_inter(self) -> int:
        return self.intermediate

    @property
    def num_experts(self) -> int:
        return self.experts

    @property
    def num_atoms(self) -> int:
        return 1

    def bind_external_stream_pool(self, device_pool: torch.Tensor) -> None:
        """Bind shared external device pool slab zero-copy for dynamic offload streaming."""
        if not self.external_stream_pool:
            raise ValueError(
                "bind_external_stream_pool requires BvtNativeTPMoE(external_stream_pool=True)"
            )
        if not isinstance(device_pool, torch.Tensor):
            raise TypeError(
                f"device_pool must be a torch.Tensor, got {type(device_pool).__name__}"
            )
        if device_pool.device != self.device:
            raise ValueError(
                f"device_pool lives on {device_pool.device}, expected {self.device}"
            )
        if not device_pool.is_contiguous():
            raise ValueError("device_pool must be contiguous")
        nbytes = int(device_pool.numel()) * int(device_pool.element_size())
        if nbytes < 16 or (nbytes % 2) != 0:
            raise ValueError(
                f"device_pool must be at least 16 bytes and even-sized, got {nbytes} B"
            )
        if self._has_real_storage(device_pool) and (device_pool.data_ptr() % 16) != 0:
            raise ValueError("device_pool must be 16-byte aligned")
        pool_u8 = device_pool.view(torch.uint8).reshape(-1)
        self.w1_codes = pool_u8
        self.w2_codes = pool_u8
        self._static_ptrs_key = None

    @property
    def persistent_tensors(self) -> tuple[str, ...]:
        if self.external_stream_pool:
            base = (
                "w1_expert_offsets",
                "w1_expert_rates",
                "w1_row_scales",
                "w2_expert_offsets",
                "w2_expert_rates",
                "w2_row_scales",
                "pair8k_lut_u8",
                "gate_up_suh",
                "down_svh",
            )
        else:
            base = (
                "w1_codes",
                "w1_expert_offsets",
                "w1_expert_rates",
                "w1_row_scales",
                "w2_codes",
                "w2_expert_offsets",
                "w2_expert_rates",
                "w2_row_scales",
                "pair8k_lut_u8",
                "gate_up_suh",
                "down_svh",
            )
        if getattr(self, "_has_distinct_w2_lut", False):
            return (*base, "w2_lut_u16")
        return base

    @property
    def resident_nbytes(self) -> int:
        return sum(
            getattr(self, k).numel() * getattr(self, k).element_size()
            for k in self.persistent_tensors
        )

    def scratch_specs(self, device: torch.device, tokens: int, config=None) -> tuple:
        eff_spec = self.launch_spec(config)
        return (
            scratch_buffer_spec(
                "trellismx_p8",
                nbytes=bvt_capacity_scratch_nbytes(eff_spec, int(tokens)),
                device=device,
                alignment=BVT32_ARENA_ALIGNMENT,
            ),
        )

    def _default_spec_and_key(self) -> tuple[BvtProgramSpec, tuple]:
        sig = (
            self.use_noalloc,
            self.m16_w2_ctas_per_sm,
            self.m16_w2_max_regs,
            self.regime0_max_r,
            self.regime1_max_m,
            self.m16_w1_4w_min_m,
            self.route_out_fp16,
            self.deterministic_prefill,
        )
        cached = self._default_launch_cache
        if cached is not None and cached[0] == sig:
            return cached[1], cached[2]
        spec = self.program_spec
        ordinal = int(self.device.index) if self.device.index is not None else 0
        key = _bvt_bundle_key(spec, ordinal)
        self._default_launch_cache = (sig, spec, key)
        return spec, key

    def launch_spec(self, config=None) -> BvtProgramSpec:
        if config is None:
            return self._default_spec_and_key()[0]
        return bvt_launch_spec(self._default_spec_and_key()[0], config)

    def install_compiled_programs(
        self, programs: BvtCompiledPrograms, tokens: int = 0, config=None
    ) -> None:
        if config is None:
            eff_spec, key = self._default_spec_and_key()
        else:
            eff_spec = self.launch_spec(config)
            ordinal = int(self.device.index) if self.device.index is not None else 0
            key = _bvt_bundle_key(eff_spec, ordinal)
        prev = self._compiled_by_spec.get(key)
        if prev is None or programs.ws_fc1 is not None or prev.ws_fc1 is None:
            self._compiled_by_spec[key] = programs
        if (
            self.device.type == "cuda"
            and programs.ws_fc2 is not None
            and not eff_spec.route_out_fp16
            and int(tokens) > 0
        ):
            chunk_cap = bvt_chunk_tokens(
                regime1_max_m=eff_spec.regime1_max_m,
                route_out_fp16=eff_spec.route_out_fp16,
                deterministic_prefill=eff_spec.deterministic_prefill,
                arm=eff_spec.arm,
                experts=eff_spec.experts,
                hidden=eff_spec.hidden,
                intermediate=eff_spec.intermediate,
                gated=eff_spec.gated,
            )
            eff_tokens = min(int(tokens), chunk_cap)
            pin_elem_bytes = 2 if programs.zero_bf16 is not None else 4
            with torch.cuda.device(self.device):
                _ensure_ws_f32_l2_limit(
                    eff_tokens * self.hidden * pin_elem_bytes,
                    self.device,
                    current_cuda_stream(),
                )

    def _require_programs(
        self,
        tokens: int,
        *,
        spec: BvtProgramSpec | None = None,
        force_prefill: bool = False,
        bundle_key: tuple | None = None,
    ) -> BvtCompiledPrograms:
        if spec is None:
            eff_spec, key = self._default_spec_and_key()
        else:
            eff_spec = spec
            if bundle_key is not None:
                key = bundle_key
            else:
                ordinal = int(self.device.index) if self.device.index is not None else 0
                key = _bvt_bundle_key(eff_spec, ordinal)
        need_prefill = (
            bool(force_prefill)
            or (eff_spec.arm in ("ws_fp16", "ws_f32"))
            or (eff_spec.arm == "auto" and int(tokens) > eff_spec.regime1_max_m)
        )
        progs = self._compiled_by_spec.get(key)
        if progs is None or (need_prefill and progs.ws_fc1 is None):
            ordinal = int(self.device.index) if self.device.index is not None else 0
            progs = compile_bvt_programs(
                eff_spec,
                int(tokens),
                ordinal,
                force_prefill=need_prefill,
            )
            self._compiled_by_spec[key] = progs
        return progs

    def _get_static_ptrs(self) -> tuple:
        w2_lut_u8 = getattr(self, "w2_lut_u8", self.pair8k_lut_u8)
        key = (
            self.w1_codes.data_ptr(),
            self.w1_expert_offsets.data_ptr(),
            self.w1_expert_rates.data_ptr(),
            self.w1_row_scales.data_ptr(),
            self.w2_codes.data_ptr(),
            self.w2_expert_offsets.data_ptr(),
            self.w2_expert_rates.data_ptr(),
            self.w2_row_scales.data_ptr(),
            self.pair8k_lut_u8.data_ptr(),
            w2_lut_u8.data_ptr(),
        )
        if self._static_ptrs_key != key:
            self._static_ptrs = tuple(_ptr_addr(a) for a in key)
            self._static_ptrs_key = key
        return self._static_ptrs

    def _get_scratch_ptrs(
        self,
        base_addr: int,
        M: int,
        route_out_fp16: bool,
        arm: str,
        include_masked_ids: bool = False,
    ) -> tuple[dict[str, tuple[int, int]], int, dict]:
        ck = (
            base_addr,
            M,
            self.regime1_max_m,
            route_out_fp16,
            arm,
            bool(include_masked_ids),
        )
        hit = self._scratch_ptr_cache.get(ck)
        if hit is not None:
            return hit
        offs, req = _bvt_scratch_layout(
            self.experts,
            self.hidden,
            self.intermediate,
            self.topk,
            M,
            regime1_max_m=self.regime1_max_m,
            route_out_fp16=route_out_fp16,
            arm=arm,
            include_masked_ids=bool(include_masked_ids),
        )
        ptrs = {name: _ptr_addr(base_addr + o) for name, (o, _) in offs.items()}
        entry = (offs, req, ptrs)
        if len(self._scratch_ptr_cache) >= 32:
            self._scratch_ptr_cache.clear()
        self._scratch_ptr_cache[ck] = entry
        return entry

    def scratch_views(
        self, tokens: int, scratch: torch.Tensor, config=None
    ) -> dict[str, torch.Tensor]:
        del config
        M = max(1, int(tokens))
        if M > self.regime1_max_m:
            raise ValueError(
                f"Bvt scratch_views route_output requires M <= regime1_max_m ({self.regime1_max_m}), got M={M}"
            )
        offs, req = _bvt_scratch_layout(
            self.experts,
            self.hidden,
            self.intermediate,
            self.topk,
            M,
            regime1_max_m=self.regime1_max_m,
        )
        if scratch.numel() * scratch.element_size() < req:
            raise ValueError(
                f"Bvt scratch too small: {scratch.numel() * scratch.element_size()} < {req}"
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
        skip_negative_offsets: bool | None = None,
        config=None,
        reserve_sms: int = 0,
        force_regime: int = -1,
        force_m16_w1: str = "",
        force_dec_n_rep: int = 0,
        force_dec_split_k: int = 0,
    ) -> torch.Tensor:
        validate_reserve_sms(reserve_sms)
        if config is None:
            eff_spec, bkey = self._default_spec_and_key()
        else:
            eff_spec = self.launch_spec(config)
            bkey = None
        arm = eff_spec.arm
        route_out_fp16 = bool(eff_spec.route_out_fp16)
        M = int(topk_ids.shape[0])
        R = M * self.topk
        if self.deterministic_prefill and arm == "ws_f32" and force_regime < 0:
            raise ValueError(
                "Bvt arm ws_f32 uses non-deterministic FP32 atomic scatter and is "
                "disallowed when deterministic_prefill=True"
            )
        if arm == "dec_n8" and self.tile_layout != "n16k128":
            raise ValueError(
                "Bvt arm 'dec_n8' only decodes tile_layout='n16k128'; "
                f"got {self.tile_layout!r} (use 'dec_n16')"
            )
        if self.device.type == "cuda":
            with torch.cuda.device(self.device):
                eff_sms = effective_cooperative_sms(
                    self.device, reserve_sms, stream=current_cuda_stream()
                )
        else:
            eff_sms = max(1, int(self.n_sms) - int(reserve_sms))
        compact_sm = (eff_sms <= 64) or (getattr(self, "_device_cc", None) == (12, 1))
        eff_regime0_max_r = (
            min(int(self.regime0_max_r), 24)
            if (compact_sm and self.tile_layout == "hyb_n32k64")
            else int(self.regime0_max_r)
        )
        regime = int(force_regime)
        if regime < 0:
            if arm in ("dec_n8", "dec_n16"):
                regime = 0
            elif arm in ("m16_8w", "m16_4w"):
                regime = 1
            elif arm in ("ws_fp16", "ws_f32"):
                regime = 2
            elif M <= 128 and R <= eff_regime0_max_r:
                regime = 0
            elif M <= self.regime1_max_m or per_route_out:
                regime = 1
            else:
                regime = 2
        if regime not in (0, 1, 2):
            raise ValueError(f"Invalid Bvt regime={regime}; expected 0, 1, or 2")
        if regime == 0 and R > 128:
            raise ValueError(
                f"Bvt Regime 0 scratch (d_act_raw) supports R <= 128; got R={R} (M={M}, topk={self.topk})"
            )
        if regime == 2 and per_route_out:
            raise ValueError("Bvt Regime 2 does not support per_route_out=True")
        needs_full_ro = _needs_full_route_out(route_out_fp16, arm)
        uses_internal_route_buf = (
            (regime < 2) or (regime == 2 and route_out_fp16)
        ) and not (per_route_out and output is not None)
        if uses_internal_route_buf and (not needs_full_ro) and M > self.regime1_max_m:
            raise ValueError(
                f"Bvt Regime {regime} internal route_output scratch requires "
                f"M <= regime1_max_m ({self.regime1_max_m}), got M={M}"
            )
        progs = self._require_programs(
            M, spec=eff_spec, force_prefill=(regime == 2), bundle_key=bkey
        )
        eff_skip_neg = (
            self.external_stream_pool
            if skip_negative_offsets is None
            else bool(skip_negative_offsets)
        )
        scratch_nbytes = scratch.numel() * scratch.element_size()
        scratch_base = scratch.data_ptr()
        offs, req, sptrs = self._get_scratch_ptrs(
            scratch_base,
            M,
            route_out_fp16,
            arm,
            include_masked_ids=(self.external_stream_pool or eff_skip_neg),
        )
        if scratch_nbytes < req:
            raise ValueError(
                f"Bvt scratch too small for M={M}: {scratch_nbytes} < {req}"
            )
        if (
            uses_internal_route_buf
            and offs["route_output"][1] < M * self.topk * self.hidden * 2
        ):
            raise ValueError(
                f"Bvt Regime {regime} internal route_output requires "
                f"{M * self.topk * self.hidden * 2} bytes, but arm={arm!r} "
                f"allocated {offs['route_output'][1]} bytes"
            )

        with torch.cuda.device(self.device):
            stream = current_cuda_stream()
            if regime == 2 and not route_out_fp16:
                pin_nbytes = (
                    int(M) * int(self.hidden) * 2
                    if (progs.ws_fc1 is not None and progs.zero_bf16 is not None)
                    else offs["d_accum_f32"][1]
                )
                _ensure_ws_f32_l2_limit(pin_nbytes, self.device, stream)
            p_pa = sptrs["packed_a"]
            p_sf = sptrs["scale_flat"]
            (
                p_w1c,
                p_w1o,
                p_w1r,
                p_w1s,
                p_w2c,
                p_w2o,
                p_w2r,
                p_w2s,
                p_lut,
                p_w2_lut,
            ) = self._get_static_ptrs()

            if not prepacked_input:
                assert x is not None
                x_c = x if x.is_contiguous() else x.contiguous()
                progs.prep_a(_ptr(x_c), p_pa, p_sf, Int32(M), stream)

            ids_c = (
                topk_ids
                if (topk_ids.dtype == torch.int32 and topk_ids.is_contiguous())
                else topk_ids.to(torch.int32).contiguous()
            )
            if per_route_out and output is not None:
                route_buf = output
                p_rt = _ptr(output)
            else:
                route_buf = None
                p_rt = (
                    sptrs["route_output"]
                    if (regime < 2 or route_out_fp16)
                    else sptrs["d_accum_f32"]
                )

            p_ids = _ptr(ids_c)
            if eff_skip_neg:
                mask_prog = progs.mask_inactive
                if mask_prog is None:
                    ordinal = (
                        int(self.device.index) if self.device.index is not None else 0
                    )
                    mask_prog = compile_bvt_mask_inactive_program(
                        self.experts, eff_spec.use_pdl, ordinal=ordinal
                    )
                p_masked = sptrs["d_masked_ids"]
                mask_prog(p_ids, p_w1o, p_w2o, p_masked, Int32(R), stream)
                p_ids = p_masked

            if regime == 0:
                p_act = sptrs["d_act_raw"]
                max_n8_r = 32 if compact_sm else 16
                if force_dec_n_rep < 0 and self.tile_layout != "n16k128":
                    raise ValueError(
                        "Bvt dec_w1_n8 only decodes tile_layout='n16k128'; "
                        f"got {self.tile_layout!r}"
                    )
                use_dec_n8 = self.tile_layout == "n16k128" and (
                    (force_dec_n_rep < 0)
                    or (force_dec_n_rep == 0 and arm == "dec_n8")
                    or (force_dec_n_rep == 0 and arm != "dec_n16" and R <= max_n8_r)
                )
                if use_dec_n8:
                    if self.tile_layout != "n16k128" or progs.dec_w1_n8 is None:
                        raise ValueError(
                            "Bvt dec_n8 only decodes tile_layout='n16k128'; "
                            f"got {self.tile_layout!r}"
                        )
                    progs.dec_w1_n8(
                        p_w1c,
                        p_w1o,
                        p_w1r,
                        p_w1s,
                        p_lut,
                        p_pa,
                        p_sf,
                        p_ids,
                        p_act,
                        Int32(R),
                        stream,
                    )
                else:
                    rep_w1 = int(force_dec_n_rep) if force_dec_n_rep > 0 else 1
                    split_k_w1 = int(force_dec_split_k)
                    max_sk_r = 48 if self.tile_layout == "hyb_n32k64" else 16
                    if (
                        split_k_w1 <= 0
                        and self.tile_layout in ("hyb_4x32", "hyb_n32k64")
                        and R <= max_sk_r
                        and rep_w1 == 1
                    ):
                        gx = (self.intermediate + 31) // 32
                        if (
                            self.tile_layout == "hyb_n32k64"
                            and (self.hidden // 64) >= 8
                        ):
                            # Fill 1 wave (<= 5 CTAs/SM, or <= 9 CTAs/SM for narrow
                            # I_local <= 256 where gx <= 8 underfills 188-SM GPUs)
                            # to eliminate tail waves!
                            sk_cap = eff_sms * (9 if gx <= 8 else 5)
                            if gx * R * 4 <= sk_cap:
                                split_k_w1 = 4
                            elif gx * R * 2 <= sk_cap:
                                split_k_w1 = 2
                            else:
                                split_k_w1 = 1
                        elif gx * R < eff_sms:
                            split_k_w1 = (
                                4
                                if (gx * R * 2 < eff_sms and (self.hidden // 64) >= 8)
                                else 2
                            )
                        else:
                            split_k_w1 = 1
                    if (
                        split_k_w1 > 1
                        and progs.dec_w1_n16_splitk is not None
                        and R <= max_sk_r
                    ):
                        p_sk = sptrs["d_w1_splitk"]
                        progs.dec_w1_n16_splitk(
                            p_w1c,
                            p_w1o,
                            p_w1r,
                            p_lut,
                            p_pa,
                            p_sf,
                            p_ids,
                            p_sk,
                            Int32(R),
                            Int32(rep_w1),
                            Int32(min(split_k_w1, 4)),
                            stream,
                        )
                        progs.dec_w1_splitk_reduce(
                            p_sk,
                            p_w1s,
                            p_ids,
                            p_act,
                            Int32(R),
                            Int32(min(split_k_w1, 4)),
                            stream,
                        )
                    else:
                        gx = ((self.intermediate + 31) // 32) // rep_w1
                        w1 = progs.select_w1_n16(gx * R, eff_sms, self.device)
                        w1(
                            p_w1c,
                            p_w1o,
                            p_w1r,
                            p_w1s,
                            p_lut,
                            p_pa,
                            p_sf,
                            p_ids,
                            p_act,
                            Int32(R),
                            Int32(rep_w1),
                            stream,
                        )

                n64_tiles = self.hidden // 64
                if force_dec_n_rep <= 0 and R <= 8:
                    progs.dec_w2_32(
                        p_w2c,
                        p_w2o,
                        p_w2r,
                        p_w2s,
                        p_w2_lut,
                        p_act,
                        p_ids,
                        p_rt,
                        Int32(R),
                        Int32(1),
                        stream,
                    )
                else:
                    rep_w2 = (
                        int(force_dec_n_rep)
                        if force_dec_n_rep > 0
                        else _pick_n_rep(n64_tiles, R, eff_sms * 6)
                    )
                    progs.dec_w2_64(
                        p_w2c,
                        p_w2o,
                        p_w2r,
                        p_w2s,
                        p_w2_lut,
                        p_act,
                        p_ids,
                        p_rt,
                        Int32(R),
                        Int32(rep_w2),
                        stream,
                    )
            elif regime == 1:
                p_stok, p_srt = sptrs["d_sorted_tok"], sptrs["d_sorted_route"]
                p_teid, p_toff, p_tcnt, p_meta = (
                    sptrs["d_tile_eid"],
                    sptrs["d_tile_off"],
                    sptrs["d_tile_cnt"],
                    sptrs["d_meta"],
                )
                p_ia, p_isf = sptrs["d_inter_a"], sptrs["d_inter_sf"]
                rg16 = progs.route_grp_16_zero if per_route_out else progs.route_grp_16
                rg16(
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
                min_8w_m = 6 if (compact_sm or self.tile_layout == "hyb_n32k64") else 16
                if not self.gated:
                    use_4w = True
                elif force_m16_w1 == "4w":
                    use_4w = True
                elif force_m16_w1 == "8w":
                    use_4w = False
                elif arm == "m16_4w":
                    use_4w = True
                elif arm == "m16_8w":
                    use_4w = False
                else:
                    use_4w = (M < min_8w_m) or (M >= self.m16_w1_4w_min_m)
                if use_4w:
                    progs.m16_w1_4w(
                        p_w1c,
                        p_w1o,
                        p_w1r,
                        p_w1s,
                        p_lut,
                        p_pa,
                        p_sf,
                        p_stok,
                        p_teid,
                        p_toff,
                        p_tcnt,
                        p_meta,
                        p_ia,
                        p_isf,
                        Int32(eff_sms * 4),
                        stream,
                    )
                else:
                    progs.m16_w1_8w(
                        p_w1c,
                        p_w1o,
                        p_w1r,
                        p_w1s,
                        p_lut,
                        p_pa,
                        p_sf,
                        p_stok,
                        p_teid,
                        p_toff,
                        p_tcnt,
                        p_meta,
                        p_ia,
                        p_isf,
                        Int32(eff_sms * 2),
                        stream,
                    )
                progs.m16_w2(
                    p_w2c,
                    p_w2o,
                    p_w2r,
                    p_w2s,
                    p_w2_lut,
                    p_ia,
                    p_isf,
                    p_srt,
                    p_teid,
                    p_toff,
                    p_tcnt,
                    p_meta,
                    p_rt,
                    Int32(eff_sms * eff_spec.m16_w2_ctas_per_sm),
                    stream,
                )
            else:
                assert topk_weights is not None
                if accumulate_output and output is None:
                    raise ValueError(
                        "BvtNativeTPMoE skip_zero_scatter=True requires a caller-owned output tensor"
                    )
                wts_c = (
                    topk_weights
                    if (
                        topk_weights.dtype == torch.float32
                        and topk_weights.is_contiguous()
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
                p_stok, p_srt = sptrs["d_sorted_tok"], sptrs["d_sorted_route"]
                p_teid, p_toff, p_tcnt, p_meta = (
                    sptrs["d_tile_eid"],
                    sptrs["d_tile_off"],
                    sptrs["d_tile_cnt"],
                    sptrs["d_meta"],
                )
                p_ia, p_isf = sptrs["d_inter_a"], sptrs["d_inter_sf"]
                if route_out_fp16:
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
                        p_lut,
                        p_pa,
                        p_sf,
                        p_stok,
                        p_teid,
                        p_toff,
                        p_tcnt,
                        p_meta,
                        p_ia,
                        p_isf,
                        Int32(eff_sms),
                        stream,
                    )
                    progs.ws_fc2(
                        p_w2c,
                        p_w2o,
                        p_w2r,
                        p_w2s,
                        p_w2_lut,
                        p_ia,
                        p_isf,
                        p_srt,
                        _ptr(wts_c),
                        p_teid,
                        p_toff,
                        p_tcnt,
                        p_meta,
                        p_rt,
                        Int32(eff_sms * 2),
                        stream,
                    )
                    reducer = (
                        progs.reduce_topk_accum
                        if accumulate_output
                        else progs.reduce_topk
                    )
                    reducer(p_rt, p_ids, _ptr(wts_c), _ptr(out_bf16), Int32(M), stream)
                    return out_bf16

                acc_off, acc_nb = offs["d_accum_f32"]
                p_acc = sptrs["d_accum_f32"]
                progs.route_grp_128(
                    p_ids,
                    p_w1r,
                    p_stok,
                    p_srt,
                    p_teid,
                    p_toff,
                    p_tcnt,
                    p_meta,
                    p_acc,
                    Int32(M),
                    stream,
                )
                # Run ws_fc1 before L2 pinning so W1 has full L2 capacity, then pin
                # the scatter target across zero-fill and ws_fc2 atomic reduction.
                progs.ws_fc1(
                    p_w1c,
                    p_w1o,
                    p_w1r,
                    p_w1s,
                    p_lut,
                    p_pa,
                    p_sf,
                    p_stok,
                    p_teid,
                    p_toff,
                    p_tcnt,
                    p_meta,
                    p_ia,
                    p_isf,
                    Int32(eff_sms),
                    stream,
                )
                use_direct_bf16 = (
                    progs.ws_fc1 is not None and progs.zero_bf16 is not None
                )
                pin_base = (
                    int(out_bf16.data_ptr())
                    if use_direct_bf16
                    else int(scratch_base + acc_off)
                )
                pin_bytes = (
                    int(M) * int(self.hidden) * 2 if use_direct_bf16 else int(acc_nb)
                )
                pinned_l2 = _pin_ws_f32_accum_l2(
                    pin_base,
                    pin_bytes,
                    self.device,
                    stream,
                )
                try:
                    if use_direct_bf16:
                        if not accumulate_output:
                            progs.zero_bf16(
                                _ptr(out_bf16), Int32(M), Int32(eff_sms), stream
                            )
                    else:
                        progs.zero_f32(p_acc, Int32(M), Int32(eff_sms), stream)
                    progs.ws_fc2(
                        p_w2c,
                        p_w2o,
                        p_w2r,
                        p_w2s,
                        p_w2_lut,
                        p_ia,
                        p_isf,
                        p_srt,
                        _ptr(wts_c),
                        p_teid,
                        p_toff,
                        p_tcnt,
                        p_meta,
                        _ptr(out_bf16) if use_direct_bf16 else p_acc,
                        Int32(eff_sms * 2),
                        stream,
                    )
                    if not use_direct_bf16:
                        caster = (
                            progs.cast_f32_accum
                            if accumulate_output
                            else progs.cast_f32
                        )
                        caster(p_acc, _ptr(out_bf16), Int32(M), Int32(eff_sms), stream)
                finally:
                    if pinned_l2:
                        _reset_ws_f32_accum_l2(stream, self.device)
                return out_bf16

            if per_route_out:
                if route_buf is None:
                    ro_off, ro_nb = offs["route_output"]
                    route_buf = (
                        scratch.view(torch.uint8)[ro_off : ro_off + ro_nb]
                        .view(torch.float16)
                        .view(M, self.topk, self.hidden)
                    )
                return route_buf

            assert topk_weights is not None
            if accumulate_output and output is None:
                raise ValueError(
                    "BvtNativeTPMoE skip_zero_scatter=True requires a caller-owned output tensor"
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

    @staticmethod
    def _has_real_storage(t: torch.Tensor) -> bool:
        if type(t) is torch.Tensor:
            return t.data_ptr() != 0
        return (
            not isinstance(t, torch._subclasses.fake_tensor.FakeTensor)
            and t.untyped_storage().data_ptr() != 0
        )

    @classmethod
    def _validate_real_storage_guards(
        cls,
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        out: torch.Tensor,
        scratch: torch.Tensor,
    ) -> None:
        """Validate 16B alignment and scratch disjointness on real storage (safe under FakeTensorMode)."""
        if (
            type(x) is torch.Tensor
            and type(out) is torch.Tensor
            and type(scratch) is torch.Tensor
            and type(topk_ids) is torch.Tensor
            and type(topk_weights) is torch.Tensor
        ):
            xp = x.data_ptr()
            if xp != 0 and (not x.is_contiguous() or (xp & 15) != 0):
                raise ValueError(
                    "BvtNativeTPMoE input x must be contiguous and 16-byte aligned"
                )
            op = out.data_ptr()
            if op != 0 and (not out.is_contiguous() or (op & 15) != 0):
                raise ValueError(
                    "BvtNativeTPMoE output must be contiguous and 16-byte aligned"
                )
            s_lo = scratch.data_ptr()
            if s_lo != 0:
                s_hi = s_lo + scratch.numel() * scratch.element_size()
                for label, tensor, t_lo in (
                    ("input x", x, xp),
                    ("topk_ids", topk_ids, topk_ids.data_ptr()),
                    ("topk_weights", topk_weights, topk_weights.data_ptr()),
                    ("output", out, op),
                ):
                    if t_lo != 0 and tensor.numel() > 0:
                        t_hi = t_lo + tensor.numel() * tensor.element_size()
                        if t_lo < s_hi and s_lo < t_hi:
                            raise ValueError(
                                f"BvtNativeTPMoE {label} tensor must not alias scratch arena"
                            )
            return
        if cls._has_real_storage(x):
            if not x.is_contiguous() or x.data_ptr() % 16 != 0:
                raise ValueError(
                    "BvtNativeTPMoE input x must be contiguous and 16-byte aligned"
                )
        if cls._has_real_storage(out):
            if not out.is_contiguous() or out.data_ptr() % 16 != 0:
                raise ValueError(
                    "BvtNativeTPMoE output must be contiguous and 16-byte aligned"
                )
        if cls._has_real_storage(scratch):
            s_lo = scratch.data_ptr()
            s_hi = s_lo + scratch.numel() * scratch.element_size()
            for label, tensor in (
                ("input x", x),
                ("topk_ids", topk_ids),
                ("topk_weights", topk_weights),
                ("output", out),
            ):
                if cls._has_real_storage(tensor) and tensor.numel() > 0:
                    t_lo = tensor.data_ptr()
                    t_hi = t_lo + tensor.numel() * tensor.element_size()
                    if t_lo < s_hi and s_lo < t_hi:
                        raise ValueError(
                            f"BvtNativeTPMoE {label} tensor must not alias scratch arena"
                        )

    def run_routed_fc1_fc2(
        self,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        *,
        scratch: torch.Tensor,
        config=None,
        reserve_sms: int = 0,
        prepacked_input: bool = True,
        skip_negative_offsets: bool | None = None,
    ) -> tuple[torch.Tensor, bool]:
        """Stage-2 entry for persistent_decode (returns FP16 [M, topk, H] route_output, True)."""
        del topk_weights
        validate_reserve_sms(reserve_sms)
        if int(topk_ids.shape[0]) == 0:
            return (
                torch.empty(
                    (0, self.topk, self.hidden),
                    dtype=torch.float16,
                    device=self.device,
                ),
                True,
            )
        route_buf = self._run_chunk(
            None,
            topk_ids,
            None,
            None,
            scratch=scratch,
            prepacked_input=prepacked_input,
            per_route_out=True,
            skip_negative_offsets=skip_negative_offsets,
            config=config,
            reserve_sms=reserve_sms,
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
        accumulate_output: bool | None = None,
        skip_negative_offsets: bool | None = None,
        force_regime: int = -1,
        force_m16_w1: str = "",
        force_dec_n_rep: int = 0,
        force_dec_split_k: int = 0,
    ) -> torch.Tensor:
        validate_reserve_sms(reserve_sms)
        M = int(x.shape[0])
        if accumulate_output is not None:
            if skip_zero_scatter and not bool(accumulate_output):
                raise ValueError(
                    "BvtNativeTPMoE received conflicting skip_zero_scatter=True "
                    "and accumulate_output=False"
                )
            acc = bool(accumulate_output)
        else:
            acc = bool(skip_zero_scatter)
        if acc and output is None:
            raise ValueError(
                "BvtNativeTPMoE accumulate_output/skip_zero_scatter=True requires a caller-owned output tensor"
            )
        out = (
            output
            if output is not None
            else torch.empty((M, self.hidden), dtype=torch.bfloat16, device=self.device)
        )
        if M == 0:
            return out
        self._validate_real_storage_guards(x, topk_ids, topk_weights, out, scratch)
        eff_spec = self.launch_spec(config)
        if self.deterministic_prefill and eff_spec.arm == "ws_f32" and force_regime < 0:
            raise ValueError(
                "Bvt arm ws_f32 uses non-deterministic FP32 atomic scatter and is "
                "disallowed when deterministic_prefill=True"
            )
        chunk_tokens = bvt_chunk_tokens(
            regime1_max_m=self.regime1_max_m,
            route_out_fp16=eff_spec.route_out_fp16,
            deterministic_prefill=(
                False if force_regime == 2 else self.deterministic_prefill
            ),
            arm=(
                "ws_fp16"
                if (force_regime == 2 and eff_spec.route_out_fp16)
                else ("ws_f32" if force_regime == 2 else eff_spec.arm)
            ),
            experts=self.experts,
            hidden=self.hidden,
            intermediate=self.intermediate,
            gated=self.gated,
        )
        if M <= chunk_tokens:
            return self._run_chunk(
                x,
                topk_ids,
                topk_weights,
                out,
                scratch=scratch,
                prepacked_input=False,
                per_route_out=False,
                accumulate_output=acc,
                skip_negative_offsets=skip_negative_offsets,
                config=config,
                reserve_sms=reserve_sms,
                force_regime=force_regime,
                force_m16_w1=force_m16_w1,
                force_dec_n_rep=force_dec_n_rep,
                force_dec_split_k=force_dec_split_k,
            )
        for off in range(0, M, chunk_tokens):
            end = min(off + chunk_tokens, M)
            self._run_chunk(
                x[off:end],
                topk_ids[off:end],
                topk_weights[off:end],
                out[off:end],
                scratch=scratch,
                prepacked_input=False,
                per_route_out=False,
                accumulate_output=acc,
                skip_negative_offsets=skip_negative_offsets,
                config=config,
                reserve_sms=reserve_sms,
                force_regime=force_regime,
                force_m16_w1=force_m16_w1,
                force_dec_n_rep=force_dec_n_rep,
                force_dec_split_k=force_dec_split_k,
            )
        return out


class BvtMultiAtomTPMoE:
    """Canonical multi-atom (e.g. LCM=2 for TP=1) Pure-CuTeDSL BVT PAIR8K MoE Runtime.

    Combines ``C`` canonical ``BvtNativeTPMoE`` atoms that share identical
    per-expert rate tables and codebook LUT while retaining independent per-atom
    row scales (``0-ULP`` fidelity for independent PTQ/QAD per TP shard).

    Execution dispatch:
      - ``num_atoms == 2``, ``tile_layout == "hyb_n32k64"``, ``1 <= M <= dual_atom_max_m``:
        runs the single-launch persistent ``BvtDualAtomDecodeKernel`` (shared input
        prep ONCE, 2x N-tile FC1, fused FP32 dual-atom FC2 + Top-K weighted sum,
        64-bit pool addressing, instant early exit on all-negative-offset passes).
      - ``M > dual_atom_max_m`` (prefill) or ``num_atoms != 2`` or legacy layouts:
        executes ``atoms[0](..., accumulate_output=acc)`` followed by
        ``atoms[1..C-1](..., accumulate_output=True)`` reusing warp-specialized
        prefill kernels cleanly.
    """

    is_v9_e2m1: bool = True
    is_bvt32: bool = True
    is_bvt_pair8k: bool = True
    is_bvt_multi_atom: bool = True
    full_coupled: bool = True
    deterministic_output: bool = True
    swiglu_clamp_after_silu: bool = False
    scale_format: str = "sfb127-fp16-row"

    def __init__(
        self,
        atoms: Sequence[BvtNativeTPMoE],
        *,
        tp_rank: int = 0,
        world_size: int = 1,
        dual_atom_max_m: int = 4,
        use_pdl: bool | None = None,
    ):
        atom_tuple = tuple(atoms)
        if not atom_tuple:
            raise ValueError("BvtMultiAtomTPMoE requires at least one atom")
        for idx, atom in enumerate(atom_tuple):
            if not isinstance(atom, BvtNativeTPMoE):
                raise TypeError(
                    f"atoms[{idx}] must be BvtNativeTPMoE, got {type(atom).__name__}"
                )
        ref = atom_tuple[0]
        check_attrs = (
            "device",
            "hidden",
            "intermediate",
            "experts",
            "topk",
            "gated",
            "activation",
            "clamp_scale",
            "codec_contract",
            "lut_entries",
            "num_luts",
            "per_rate_lut",
            "sign_xor_mode",
            "w1_sign_xor_mode",
            "w2_sign_xor_mode",
            "w2_lut_entries",
            "w2_per_rate_lut",
            "allow_dual2_w1",
            "allow_dual2_w2",
            "allow_dual2_hi_w1",
            "allow_dual2_hi_w2",
            "tile_layout",
            "rate_s_bits",
            "rate_s_bits_packed",
            "apply_h128_in",
            "apply_h128_mid",
            "w2_output_h512_fused",
            "codebook_lut_sha256",
            "external_stream_pool",
        )
        for idx, atom in enumerate(atom_tuple[1:], start=1):
            for attr in check_attrs:
                if getattr(atom, attr) != getattr(ref, attr):
                    raise ValueError(
                        f"BvtMultiAtomTPMoE atoms[{idx}].{attr}="
                        f"{getattr(atom, attr)!r} != atoms[0].{attr}="
                        f"{getattr(ref, attr)!r}"
                    )
            if (
                tuple(atom.w1_expert_rates.shape) != tuple(ref.w1_expert_rates.shape)
                or atom.w1_expert_rates.dtype != ref.w1_expert_rates.dtype
            ):
                raise ValueError(
                    f"BvtMultiAtomTPMoE atoms[{idx}].w1_expert_rates shape/dtype mismatch"
                )
            if (
                tuple(atom.w2_expert_rates.shape) != tuple(ref.w2_expert_rates.shape)
                or atom.w2_expert_rates.dtype != ref.w2_expert_rates.dtype
            ):
                raise ValueError(
                    f"BvtMultiAtomTPMoE atoms[{idx}].w2_expert_rates shape/dtype mismatch"
                )
            if (
                BvtNativeTPMoE._has_real_storage(ref.w1_expert_rates)
                and BvtNativeTPMoE._has_real_storage(atom.w1_expert_rates)
                and ref.w1_expert_rates.data_ptr() != atom.w1_expert_rates.data_ptr()
            ):
                if not bool(torch.equal(ref.w1_expert_rates, atom.w1_expert_rates)):
                    raise ValueError(
                        f"BvtMultiAtomTPMoE atoms[{idx}].w1_expert_rates differs from atoms[0]"
                    )
            if (
                BvtNativeTPMoE._has_real_storage(ref.w2_expert_rates)
                and BvtNativeTPMoE._has_real_storage(atom.w2_expert_rates)
                and ref.w2_expert_rates.data_ptr() != atom.w2_expert_rates.data_ptr()
            ):
                if not bool(torch.equal(ref.w2_expert_rates, atom.w2_expert_rates)):
                    raise ValueError(
                        f"BvtMultiAtomTPMoE atoms[{idx}].w2_expert_rates differs from atoms[0]"
                    )
        if not (1 <= int(dual_atom_max_m) <= BVT_DUAL_ATOM_MAX_TOKENS):
            raise ValueError(
                f"dual_atom_max_m must be in [1, {BVT_DUAL_ATOM_MAX_TOKENS}], "
                f"got {dual_atom_max_m}"
            )

        self.atoms: tuple[BvtNativeTPMoE, ...] = atom_tuple
        self.num_atoms: int = len(atom_tuple)
        self.layer: int = int(ref.layer)
        self.tp_rank: int = int(tp_rank)
        self.world_size: int = int(world_size)
        self.device: torch.device = ref.device
        self.experts: int = int(ref.experts)
        self.num_experts: int = self.experts
        self.hidden: int = int(ref.hidden)
        self.hidden_size: int = self.hidden
        self.inter_local: int = int(ref.intermediate)
        self.total_inter: int = self.num_atoms * self.inter_local
        self.intermediate: int = self.total_inter
        self.topk: int = int(ref.topk)
        self.gated: bool = bool(ref.gated)
        self.activation: str = str(ref.activation)
        self.swiglu_limit: float = float(ref.swiglu_limit)
        self.clamp_scale: float = float(ref.clamp_scale)
        self.codec_contract: str = str(ref.codec_contract)
        self.lut_entries: int = int(ref.lut_entries)
        self.num_luts: int = int(ref.num_luts)
        self.per_rate_lut: bool = bool(ref.per_rate_lut)
        self.sign_xor_mode: str = str(ref.sign_xor_mode)
        self.tile_layout: str = str(ref.tile_layout)
        self.rate_s_bits = ref.rate_s_bits
        self.rate_s_bits_packed: int = int(ref.rate_s_bits_packed)
        self.rate_set: tuple[str, ...] = tuple(ref.rate_set)
        self.codebook: str = str(ref.codebook)
        self.alphabet: str = str(ref.alphabet)
        self.codebook_lut_sha256: str = str(ref.codebook_lut_sha256)
        self.pair8k_lut_sha256: str = str(ref.pair8k_lut_sha256)
        self.apply_h128_in: bool = bool(ref.apply_h128_in)
        self.apply_h128_mid: bool = bool(ref.apply_h128_mid)
        self.w2_output_h512_fused: bool = bool(ref.w2_output_h512_fused)
        self.external_stream_pool: bool = bool(ref.external_stream_pool)
        self.use_pdl: bool = bool(ref.use_pdl if use_pdl is None else use_pdl)
        self.use_noalloc: bool = bool(ref.use_noalloc)
        self.dual_atom_max_m: int = int(dual_atom_max_m)
        self.sidecar_manifest_sha256: str = str(ref.sidecar_manifest_sha256)

        self.w1_offsets_atoms: tuple[torch.Tensor, ...] = tuple(
            a.w1_expert_offsets for a in atom_tuple
        )
        self.w2_offsets_atoms: tuple[torch.Tensor, ...] = tuple(
            a.w2_expert_offsets for a in atom_tuple
        )
        self.w1_scales_atoms: tuple[torch.Tensor, ...] = tuple(
            a.w1_row_scales for a in atom_tuple
        )
        self.w2_scales_atoms: tuple[torch.Tensor, ...] = tuple(
            a.w2_row_scales for a in atom_tuple
        )
        self.w1_expert_rates: torch.Tensor = ref.w1_expert_rates
        self.w2_expert_rates: torch.Tensor = ref.w2_expert_rates
        self.pair8k_lut_u8: torch.Tensor = ref.pair8k_lut_u8
        self.gate_up_suh: torch.Tensor = ref.gate_up_suh
        self.down_svh: torch.Tensor = ref.down_svh

        self._dual_sync_buf: torch.Tensor = init_bvt_dual_atom_sync(self.device)
        self._dual_compiled_by_key: dict[tuple, tuple[Any, int]] = {}
        self._dual_measured_bpsm: dict[tuple, int | None] = {}
        self._dual_scratch_cache: dict[
            tuple, tuple[dict[str, tuple[int, int]], int, dict]
        ] = {}

    @property
    def is_external_stream_pool(self) -> bool:
        return self.external_stream_pool

    @property
    def lut_u16(self) -> torch.Tensor:
        return self.pair8k_lut_u8.view(torch.uint16)

    @property
    def w1_codes(self) -> torch.Tensor:
        return self.atoms[0].w1_codes

    @property
    def w2_codes(self) -> torch.Tensor:
        return self.atoms[0].w2_codes

    @property
    def w1_expert_offsets(self) -> torch.Tensor:
        return self.w1_offsets_atoms[0]

    @property
    def w2_expert_offsets(self) -> torch.Tensor:
        return self.w2_offsets_atoms[0]

    @property
    def w1_row_scales(self) -> torch.Tensor:
        return self.w1_scales_atoms[0]

    @property
    def w2_row_scales(self) -> torch.Tensor:
        return self.w2_scales_atoms[0]

    @property
    def resident_nbytes(self) -> int:
        seen: set[tuple[torch.device, int, int]] = set()
        total = 0

        def _add_tensor(t: torch.Tensor) -> None:
            nonlocal total
            nb = int(t.numel()) * int(t.element_size())
            if BvtNativeTPMoE._has_real_storage(t):
                key = (t.device, int(t.data_ptr()), nb)
                if key in seen:
                    return
                seen.add(key)
            total += nb

        for atom in self.atoms:
            for attr in atom.persistent_tensors:
                _add_tensor(getattr(atom, attr))
        _add_tensor(self._dual_sync_buf)
        return total

    @property
    def program_spec(self) -> BvtProgramSpec:
        ref = self.atoms[0]
        return BvtProgramSpec(
            experts=self.experts,
            hidden=self.hidden,
            intermediate=self.inter_local,
            topk=self.topk,
            apply_h128_in=self.apply_h128_in,
            apply_h128_mid=self.apply_h128_mid,
            gated=self.gated,
            activation=self.activation,
            clamp_scale=self.clamp_scale,
            lut_entries=self.lut_entries,
            per_rate_lut=self.per_rate_lut,
            sign_xor_mode=self.sign_xor_mode,
            w1_sign_xor_mode=ref.w1_sign_xor_mode,
            w2_sign_xor_mode=ref.w2_sign_xor_mode,
            w2_lut_entries=ref.w2_lut_entries,
            w2_per_rate_lut=ref.w2_per_rate_lut,
            allow_dual2_w1=ref.allow_dual2_w1,
            allow_dual2_w2=ref.allow_dual2_w2,
            allow_dual2_hi_w1=ref.allow_dual2_hi_w1,
            allow_dual2_hi_w2=ref.allow_dual2_hi_w2,
            tile_layout=self.tile_layout,
            rate_s_bits_packed=self.rate_s_bits_packed,
            use_pdl=self.use_pdl,
            use_noalloc=self.use_noalloc,
            dec_w1_pre_expand_x=ref.dec_w1_pre_expand_x,
            m16_w2_ctas_per_sm=ref.m16_w2_ctas_per_sm,
            m16_w2_max_regs=ref.m16_w2_max_regs,
            regime0_max_r=ref.regime0_max_r,
            regime1_max_m=ref.regime1_max_m,
            m16_w1_4w_min_m=ref.m16_w1_4w_min_m,
            route_out_fp16=ref.route_out_fp16,
            deterministic_prefill=ref.deterministic_prefill,
            external_stream_pool=self.external_stream_pool,
            num_atoms=self.num_atoms,
            dual_atom_max_m=self.dual_atom_max_m,
        )

    def launch_spec(self, config=None) -> BvtProgramSpec:
        spec = self.program_spec
        if config is None:
            return spec
        return bvt_launch_spec(spec, config)

    def bind_external_stream_pool(self, device_pool: torch.Tensor) -> None:
        """Bind shared external device pool slab zero-copy across all atoms."""
        if not self.external_stream_pool:
            raise ValueError(
                "bind_external_stream_pool requires atoms built with external_stream_pool=True"
            )
        for atom in self.atoms:
            atom.bind_external_stream_pool(device_pool)

    def scratch_specs(
        self,
        device: torch.device,
        max_tokens: int | None = None,
        config=None,
        *,
        tokens: int | None = None,
    ) -> tuple:
        eff_tokens = max_tokens if max_tokens is not None else tokens
        if eff_tokens is None:
            raise TypeError("scratch_specs requires max_tokens (or tokens)")
        eff_spec = self.launch_spec(config)
        return (
            scratch_buffer_spec(
                "trellismx_p8",
                nbytes=bvt_capacity_scratch_nbytes(eff_spec, int(eff_tokens)),
                device=device,
                alignment=BVT32_ARENA_ALIGNMENT,
            ),
        )

    def _dual_prog_key(self, spec: BvtProgramSpec) -> tuple:
        ordinal = int(self.device.index) if self.device.index is not None else 0
        return (
            ordinal,
            spec.experts,
            spec.topk,
            spec.hidden,
            spec.intermediate,
            spec.apply_h128_in,
            spec.apply_h128_mid,
            bool(spec.gated),
            str(spec.activation),
            float(spec.clamp_scale),
            int(spec.lut_entries),
            bool(spec.per_rate_lut),
            str(spec.sign_xor_mode),
            bool(spec.use_noalloc),
            bool(spec.use_pdl),
            int(spec.rate_s_bits_packed),
        )

    def install_compiled_programs(
        self,
        programs: BvtMultiAtomCompiledPrograms | BvtCompiledPrograms,
        tokens: int = 0,
        config=None,
    ) -> None:
        eff_spec = self.launch_spec(config)
        if isinstance(programs, BvtMultiAtomCompiledPrograms):
            if programs.dual_atom_decode is not None:
                dkey = self._dual_prog_key(eff_spec)
                self._dual_compiled_by_key[dkey] = (
                    programs.dual_atom_decode,
                    int(programs.dual_atom_target_ctas_per_sm),
                )
            for atom in self.atoms:
                atom.install_compiled_programs(
                    programs.atom_programs, tokens=tokens, config=config
                )
        else:
            for atom in self.atoms:
                atom.install_compiled_programs(programs, tokens=tokens, config=config)

    def _require_dual_program(self, spec: BvtProgramSpec) -> tuple[Any, int, tuple]:
        dkey = self._dual_prog_key(spec)
        hit = self._dual_compiled_by_key.get(dkey)
        if hit is not None:
            return hit[0], hit[1], dkey
        ordinal = int(self.device.index) if self.device.index is not None else 0
        prog, target_ctas = compile_bvt_dual_atom_program(
            spec.experts,
            spec.topk,
            spec.hidden,
            spec.intermediate,
            spec.apply_h128_in,
            spec.apply_h128_mid,
            spec.gated,
            spec.activation,
            spec.clamp_scale,
            spec.lut_entries,
            spec.per_rate_lut,
            spec.sign_xor_mode,
            spec.use_noalloc,
            spec.use_pdl,
            spec.rate_s_bits_packed,
            ordinal=ordinal,
        )
        self._dual_compiled_by_key[dkey] = (prog, int(target_ctas))
        return prog, int(target_ctas), dkey

    def _get_dual_scratch_ptrs(
        self, base_addr: int, M: int
    ) -> tuple[dict[str, tuple[int, int]], int, dict]:
        ck = (base_addr, M)
        hit = self._dual_scratch_cache.get(ck)
        if hit is not None:
            return hit
        offs, req = _bvt_dual_atom_scratch_layout(
            self.experts,
            self.hidden,
            self.inter_local,
            self.topk,
            M,
        )
        ptrs = {name: _ptr_addr(base_addr + o) for name, (o, _) in offs.items()}
        entry = (offs, req, ptrs)
        if len(self._dual_scratch_cache) >= 32:
            self._dual_scratch_cache.clear()
        self._dual_scratch_cache[ck] = entry
        return entry

    def _can_use_dual_atom_kernel(self, M: int) -> bool:
        m = int(M)
        ref = self.atoms[0]
        return (
            self.num_atoms == 2
            and self.tile_layout == "hyb_n32k64"
            and 1 <= m <= self.dual_atom_max_m
            and m * self.topk <= 128
            and ref.w1_sign_xor_mode == self.sign_xor_mode
            and ref.w2_sign_xor_mode == self.sign_xor_mode
            and not getattr(ref, "_has_distinct_w2_lut", False)
            and not bool(ref.allow_dual2_w1)
            and not bool(ref.allow_dual2_w2)
            and not bool(ref.allow_dual2_hi_w1)
            and not bool(ref.allow_dual2_hi_w2)
        )

    def scratch_views(
        self, tokens: int, scratch: torch.Tensor, config=None
    ) -> dict[str, torch.Tensor]:
        M = max(1, int(tokens))
        eff_spec = self.launch_spec(config)
        if self._can_use_dual_atom_kernel(M) and eff_spec.arm in ("auto", "dec_n16"):
            offs, req = _bvt_dual_atom_scratch_layout(
                self.experts, self.hidden, self.inter_local, self.topk, M
            )
            if scratch.numel() * scratch.element_size() < req:
                raise ValueError(
                    f"Bvt dual-atom scratch too small: "
                    f"{scratch.numel() * scratch.element_size()} < {req}"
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
        return self.atoms[0].scratch_views(M, scratch)

    def _launch_dual_atom(
        self,
        x: torch.Tensor | None,
        topk_weights: torch.Tensor | None,
        topk_ids: torch.Tensor,
        out: torch.Tensor,
        *,
        scratch: torch.Tensor,
        config=None,
        reserve_sms: int = 0,
        accumulate_output: bool = False,
        skip_negative_offsets: bool = False,
        prepacked_input: bool = False,
        per_route_out: bool = False,
    ) -> torch.Tensor:
        validate_reserve_sms(reserve_sms)
        M = int(topk_ids.shape[0])
        eff_spec = self.launch_spec(config)
        prog, target_ctas, dkey = self._require_dual_program(eff_spec)
        scratch_nbytes = scratch.numel() * scratch.element_size()
        offs, req, sptrs = self._get_dual_scratch_ptrs(scratch.data_ptr(), M)
        if scratch_nbytes < req:
            raise ValueError(
                f"Bvt dual-atom scratch too small for M={M}: {scratch_nbytes} < {req}"
            )
        ids_c = (
            topk_ids
            if (topk_ids.dtype == torch.int32 and topk_ids.is_contiguous())
            else topk_ids.to(torch.int32).contiguous()
        )
        if topk_weights is not None:
            wts_c = (
                topk_weights
                if (
                    topk_weights.dtype == torch.float32 and topk_weights.is_contiguous()
                )
                else topk_weights.to(torch.float32).contiguous()
            )
            p_wts = _ptr(wts_c)
        elif per_route_out:
            p_wts = sptrs["d_meta"]
        else:
            raise ValueError(
                "BvtMultiAtomTPMoE dual-atom decode requires topk_weights "
                "when per_route_out=False"
            )
        if prepacked_input:
            p_x = sptrs["packed_a"]
        else:
            assert x is not None
            x_c = x if x.is_contiguous() else x.contiguous()
            p_x = _ptr(x_c)

        a0, a1 = self.atoms[0], self.atoms[1]
        flags = 0
        if accumulate_output:
            flags |= DUAL_FLAG_ACCUMULATE
        if skip_negative_offsets:
            flags |= DUAL_FLAG_SKIP_NEGATIVE
        if prepacked_input:
            flags |= DUAL_FLAG_PREPACKED_INPUT
        if per_route_out:
            flags |= DUAL_FLAG_PER_ROUTE_OUT

        ptr_args = (
            p_x,
            p_wts,
            _ptr(ids_c),
            _ptr(a0.w1_codes),
            _ptr(a0.w1_expert_offsets),
            _ptr(a0.w1_row_scales),
            _ptr(a0.w2_codes),
            _ptr(a0.w2_expert_offsets),
            _ptr(a0.w2_row_scales),
            _ptr(a1.w1_codes),
            _ptr(a1.w1_expert_offsets),
            _ptr(a1.w1_row_scales),
            _ptr(a1.w2_codes),
            _ptr(a1.w2_expert_offsets),
            _ptr(a1.w2_row_scales),
            _ptr(self.w1_expert_rates),
            _ptr(self.w2_expert_rates),
            _ptr(self.pair8k_lut_u8),
            _ptr(out),
            sptrs["packed_a"],
            sptrs["scale_flat"],
            sptrs["d_act_dual"],
            sptrs["d_active_routes"],
            sptrs["d_meta"],
            _ptr(self._dual_sync_buf),
        )
        with torch.cuda.device(self.device):
            stream = current_cuda_stream()
            bpsm = launch_bvt_dual_atom_decode(
                prog,
                target_ctas_per_sm=target_ctas,
                device=self.device,
                reserve_sms=reserve_sms,
                measured_bpsm=self._dual_measured_bpsm.get(dkey),
                ptr_args=ptr_args,
                m_tokens=M,
                flags=flags,
                stream=stream,
            )
            if bpsm is not None:
                self._dual_measured_bpsm[dkey] = bpsm
        return out

    def run_routed_fc1_fc2(
        self,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        *,
        scratch: torch.Tensor,
        config=None,
        reserve_sms: int = 0,
        prepacked_input: bool = True,
        skip_negative_offsets: bool | None = None,
    ) -> tuple[torch.Tensor, bool]:
        """Stage-2 entry for 3-stage persistent_decode (returns FP16 [M, topk, H], True)."""
        validate_reserve_sms(reserve_sms)
        M = int(topk_ids.shape[0])
        if M == 0:
            return (
                torch.empty(
                    (0, self.topk, self.hidden),
                    dtype=torch.float16,
                    device=self.device,
                ),
                True,
            )
        eff_skip_neg = (
            self.external_stream_pool
            if skip_negative_offsets is None
            else bool(skip_negative_offsets)
        )
        eff_spec = self.launch_spec(config)
        if self._can_use_dual_atom_kernel(M) and eff_spec.arm in ("auto", "dec_n16"):
            offs, req = _bvt_dual_atom_scratch_layout(
                self.experts, self.hidden, self.inter_local, self.topk, M
            )
            if scratch.numel() * scratch.element_size() < req:
                raise ValueError(
                    f"Bvt dual-atom scratch too small for M={M}: "
                    f"{scratch.numel() * scratch.element_size()} < {req}"
                )
            ro_off, ro_nb = offs["route_output"]
            route_buf = (
                scratch.view(torch.uint8)[ro_off : ro_off + ro_nb]
                .view(torch.float16)
                .view(M, self.topk, self.hidden)
            )
            self._launch_dual_atom(
                None,
                topk_weights,
                topk_ids,
                route_buf,
                scratch=scratch,
                config=config,
                reserve_sms=reserve_sms,
                accumulate_output=False,
                skip_negative_offsets=eff_skip_neg,
                prepacked_input=prepacked_input,
                per_route_out=True,
            )
            return route_buf, True

        if self.num_atoms == 1:
            return self.atoms[0].run_routed_fc1_fc2(
                topk_weights,
                topk_ids,
                scratch=scratch,
                config=config,
                reserve_sms=reserve_sms,
                prepacked_input=prepacked_input,
                skip_negative_offsets=eff_skip_neg,
            )

        a0 = self.atoms[0]
        _, single_req = _bvt_scratch_layout(
            self.experts,
            self.hidden,
            self.inter_local,
            self.topk,
            M,
            regime1_max_m=a0.regime1_max_m,
            route_out_fp16=eff_spec.route_out_fp16,
            arm=eff_spec.arm,
            include_masked_ids=(self.external_stream_pool or eff_skip_neg),
        )
        acc_off = (single_req + BVT32_ARENA_ALIGNMENT - 1) & ~(
            BVT32_ARENA_ALIGNMENT - 1
        )
        acc_nb = M * self.topk * self.hidden * 2
        total_req = acc_off + acc_nb
        scratch_nbytes = scratch.numel() * scratch.element_size()
        if scratch_nbytes < total_req:
            raise ValueError(
                f"Bvt multi-atom per-route scratch too small for M={M}: "
                f"{scratch_nbytes} < {total_req}"
            )
        acc_buf = (
            scratch.view(torch.uint8)[acc_off : acc_off + acc_nb]
            .view(torch.float16)
            .view(M, self.topk, self.hidden)
        )
        a0._run_chunk(
            None,
            topk_ids,
            None,
            acc_buf,
            scratch=scratch,
            prepacked_input=prepacked_input,
            per_route_out=True,
            skip_negative_offsets=eff_skip_neg,
            config=config,
            reserve_sms=reserve_sms,
        )
        for atom in self.atoms[1:]:
            ri, _ = atom.run_routed_fc1_fc2(
                topk_weights,
                topk_ids,
                scratch=scratch,
                config=config,
                reserve_sms=reserve_sms,
                prepacked_input=prepacked_input,
                skip_negative_offsets=eff_skip_neg,
            )
            acc_buf.add_(ri)
        return acc_buf, True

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
        accumulate_output: bool | None = None,
        skip_negative_offsets: bool | None = None,
        force_dual_atom: bool | None = None,
        force_regime: int = -1,
        force_m16_w1: str = "",
        force_dec_n_rep: int = 0,
        force_dec_split_k: int = 0,
    ) -> torch.Tensor:
        validate_reserve_sms(reserve_sms)
        M = int(x.shape[0])
        if accumulate_output is not None:
            if skip_zero_scatter and not bool(accumulate_output):
                raise ValueError(
                    "BvtMultiAtomTPMoE received conflicting skip_zero_scatter=True "
                    "and accumulate_output=False"
                )
            acc = bool(accumulate_output)
        else:
            acc = bool(skip_zero_scatter)
        if acc and output is None:
            raise ValueError(
                "BvtMultiAtomTPMoE accumulate_output/skip_zero_scatter=True "
                "requires a caller-owned output tensor"
            )
        out = (
            output
            if output is not None
            else torch.empty((M, self.hidden), dtype=torch.bfloat16, device=self.device)
        )
        if M == 0:
            return out
        BvtNativeTPMoE._validate_real_storage_guards(
            x, topk_ids, topk_weights, out, scratch
        )
        eff_spec = self.launch_spec(config)
        eff_skip_neg = (
            self.external_stream_pool
            if skip_negative_offsets is None
            else bool(skip_negative_offsets)
        )
        if force_dual_atom is True and not self._can_use_dual_atom_kernel(M):
            raise ValueError(
                f"force_dual_atom=True requires num_atoms==2, tile_layout=='hyb_n32k64', "
                f"1 <= M <= {self.dual_atom_max_m}, and M * topk <= 128; got "
                f"num_atoms={self.num_atoms}, tile_layout={self.tile_layout!r}, "
                f"M={M}, topk={self.topk}"
            )
        use_dual = (
            self._can_use_dual_atom_kernel(M)
            and force_regime < 0
            and force_dual_atom is not False
            and (force_dual_atom is True or eff_spec.arm in ("auto", "dec_n16"))
        )
        if use_dual:
            return self._launch_dual_atom(
                x,
                topk_weights,
                topk_ids,
                out,
                scratch=scratch,
                config=config,
                reserve_sms=reserve_sms,
                accumulate_output=acc,
                skip_negative_offsets=eff_skip_neg,
                prepacked_input=False,
                per_route_out=False,
            )
        self.atoms[0](
            x,
            topk_weights,
            topk_ids,
            out,
            scratch=scratch,
            config=config,
            reserve_sms=reserve_sms,
            accumulate_output=acc,
            skip_negative_offsets=eff_skip_neg,
            force_regime=force_regime,
            force_m16_w1=force_m16_w1,
            force_dec_n_rep=force_dec_n_rep,
            force_dec_split_k=force_dec_split_k,
        )
        for atom in self.atoms[1:]:
            atom(
                x,
                topk_weights,
                topk_ids,
                out,
                scratch=scratch,
                config=config,
                reserve_sms=reserve_sms,
                accumulate_output=True,
                skip_negative_offsets=eff_skip_neg,
                force_regime=force_regime,
                force_m16_w1=force_m16_w1,
                force_dec_n_rep=force_dec_n_rep,
                force_dec_split_k=force_dec_split_k,
            )
        return out
