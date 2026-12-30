# SPDX-FileCopyrightText: Copyright (c) 2026 Antonio Fiumano (@repne, https://github.com/repne/isoindex)
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared lifecycle, scratch planning, and device-scoped dispatch for IsoIndex."""

from __future__ import annotations

import threading
from dataclasses import dataclass, replace

import torch

from b12x._lib.compile_plan import attach_programs, load_programs
from b12x._lib.compile_pool import CompileJob
from b12x._lib.compiler import KernelCompileSpec, run_compiled
from b12x._lib.compiler import compile as b12x_compile
from b12x._lib.device_constants import allocate_constant
from b12x._lib.program_cache import program_cache
from b12x._lib.scratch import ScratchBufferSpec
from b12x.preparation import FrozenMapping, MemoryRequirements, Plan, PreparedCall

from ._tuning import (
    D_IDX,
    HIST_BINS,
    LSB_BITS,
    PAGE_SIZE_GROUPS,
    TUNING,
    IsoIndexConfig,
    IsoIndexQuery,
    bytes_per_page,
    plane_specs,
    resolve_ctas,
    validate_config,
    validate_query,
)
from .reference import IsoIndexGauge, compute_nested_tables_cpu

_COMPILE_VERSION = 4
_TORCH_DTYPE_BY_NAME: dict[str, torch.dtype] = {
    "uint8": torch.uint8,
    "float16": torch.float16,
}


class IsoIndexPagedPool:
    """Zero-copy paged MMA-lane 2+2b (16.5 B/tok) or 2+4b (24.5 B/tok) indexer pool.

    All backing plane views must be contiguous, non-grad, and 8-byte aligned
    (required by vectorized 64-bit LSB loads in 4-bit refinement).
    """

    PAGE_SIZE_GROUPS = PAGE_SIZE_GROUPS

    def __init__(
        self,
        msb_u8: torch.Tensor,
        lsb_u8: torch.Tensor,
        scale_s2: torch.Tensor,
    ) -> None:
        num_pages = int(msb_u8.shape[0])
        lsb_bytes = int(lsb_u8.shape[2]) if lsb_u8.ndim == 3 else -1
        lsb_bits = 4 if lsb_bytes == 64 else (2 if lsb_bytes == 32 else -1)
        if num_pages <= 0 or lsb_bits not in LSB_BITS:
            raise ValueError(
                f"Invalid IsoIndexPagedPool shapes msb={tuple(msb_u8.shape)} lsb={tuple(lsb_u8.shape)}"
            )
        dev = msb_u8.device
        planes = {"msb_u8": msb_u8, "lsb_u8": lsb_u8, "scale_s2": scale_s2}
        for name, expected_shape, dt_name in plane_specs(num_pages, lsb_bits):
            t = planes[name]
            expected_dt = _TORCH_DTYPE_BY_NAME[dt_name]
            if t.requires_grad:
                raise ValueError(
                    f"IsoIndexPagedPool plane {name!r} must not require grad"
                )
            if (
                t.device != dev
                or t.dtype != expected_dt
                or tuple(t.shape) != expected_shape
                or not t.is_contiguous()
            ):
                raise ValueError(
                    f"IsoIndexPagedPool plane {name!r} mismatch: got "
                    f"shape={tuple(t.shape)} dtype={t.dtype} device={t.device}"
                )
            if t.data_ptr() % 8 != 0:
                raise ValueError(
                    f"IsoIndexPagedPool plane {name!r} must be 8-byte aligned, "
                    f"got data_ptr={t.data_ptr()}"
                )
        self.num_pages = num_pages
        self.lsb_bits = lsb_bits
        self.device = dev
        self.msb_u8 = msb_u8
        self.msb_u32 = msb_u8.view(torch.uint32).view(num_pages, PAGE_SIZE_GROUPS, 8)
        self.lsb_u8 = lsb_u8
        self.lsb_u32 = lsb_u8.view(torch.uint32).view(
            num_pages, PAGE_SIZE_GROUPS, lsb_bytes // 4
        )
        self.scale_s2 = scale_s2

    @classmethod
    def from_views(
        cls,
        msb_u8: torch.Tensor,
        lsb_u8: torch.Tensor,
        scale_s2: torch.Tensor,
    ) -> "IsoIndexPagedPool":
        return cls(msb_u8, lsb_u8, scale_s2)

    @classmethod
    def allocate(
        cls,
        num_pages: int,
        lsb_bits: int,
        device: torch.device | str,
    ) -> "IsoIndexPagedPool":
        dev = torch.device(device)
        tensors = {
            name: torch.empty(shape, device=dev, dtype=_TORCH_DTYPE_BY_NAME[dt_name])
            for name, shape, dt_name in plane_specs(num_pages, lsb_bits)
        }
        return cls(tensors["msb_u8"], tensors["lsb_u8"], tensors["scale_s2"])

    def bytes_per_page(self) -> int:
        return bytes_per_page(self.lsb_bits)

    def nbytes(self) -> int:
        return self.num_pages * self.bytes_per_page()


@program_cache(scope="preparation")
def compile_isoindex_select(query_payload, config_payload, ordinal):
    from cutlass import Float32, Int32, Int64

    from ._kernels_qsa import dummy_ptrs

    query = IsoIndexQuery(**dict(query_payload))
    config = IsoIndexConfig.from_config(FrozenMapping(config_payload))
    validate_query(query)
    validate_config(query, config)

    with torch.cuda.device(ordinal):
        from b12x._lib.utils.device import current_cuda_stream

        stream = current_cuda_stream()
        d_f32, d_bf16, d_f16, d_i32, d_i64, d_u32, d_u8 = dummy_ptrs()

        if query.variant == "qsa":
            from ._kernels_qsa import (
                IsoIndexBalancedRefineKernel,
                IsoIndexFilterKernel,
                IsoIndexHistThreshKernel,
                IsoIndexPass1Kernel,
                IsoIndexPass1QuadKernel,
                IsoIndexPrepKernel,
                IsoIndexTopK512ExpandKernel,
            )

            prep = b12x_compile(
                IsoIndexPrepKernel(apply_norm_rope=query.apply_norm_rope),
                (
                    d_bf16,
                    d_i64,
                    d_f32,
                    d_f32,
                    d_f32,
                    d_f32,
                    d_f32,
                    d_f32,
                    d_f32,
                    d_f32,
                    d_u8,
                    d_f32,
                    d_i32,
                    d_i32,
                    d_i32,
                ),
                Int32(1),
                Int64(64),
                Float32(1e-6),
                stream,
                compile_spec=KernelCompileSpec.from_key(
                    "attention.isoindex.qsa.prep",
                    _COMPILE_VERSION,
                    (("apply_norm_rope", query.apply_norm_rope),),
                ),
            )
            p1_cls = (
                IsoIndexPass1QuadKernel if config.pass1_quad else IsoIndexPass1Kernel
            )
            p1 = b12x_compile(
                p1_cls(),
                (
                    d_u32,
                    d_f32,
                    d_u32,
                    d_f16,
                    d_i32,
                    d_i64,
                    d_i64,
                    d_i32,
                    d_u32,
                    d_i32,
                    d_i32,
                ),
                Int32(4 if config.pass1_quad else 1),
                Int64(64),
                Int64(2),
                Int64(4),
                Int64(2),
                Int32(1),
                Float32(1.0),
                stream,
                compile_spec=KernelCompileSpec.from_key(
                    "attention.isoindex.qsa.pass1",
                    _COMPILE_VERSION,
                    (("pass1_quad", config.pass1_quad),),
                ),
            )
            th = b12x_compile(
                IsoIndexHistThreshKernel(),
                (d_i32, d_i32, d_f32),
                Int32(1),
                stream,
                compile_spec=KernelCompileSpec.from_key(
                    "attention.isoindex.qsa.hist_thresh", _COMPILE_VERSION, ()
                ),
            )
            flt = b12x_compile(
                IsoIndexFilterKernel(vec4=config.filter_vec4),
                (d_u32, d_f32, d_i64, d_i64, d_i32, d_i32, d_i32, d_f32, d_i32),
                Int32(1),
                Int64(64),
                Int64(1),
                Int32(64),
                Int32(1),
                stream,
                compile_spec=KernelCompileSpec.from_key(
                    "attention.isoindex.qsa.filter",
                    _COMPILE_VERSION,
                    (("vec4", config.filter_vec4),),
                ),
            )
            ref = b12x_compile(
                IsoIndexBalancedRefineKernel(
                    lsb_bits=query.lsb_bits, cache_nc=config.refine_cache_nc
                ),
                (
                    d_i32,
                    d_i32,
                    d_f32,
                    d_f32,
                    d_f32,
                    d_u32,
                    d_u32,
                    d_f16,
                    d_i32,
                    d_i64,
                    d_i32,
                    d_f32,
                ),
                Int32(1),
                Int64(2),
                Int64(1),
                Int64(2),
                Int32(64),
                Int32(1),
                stream,
                compile_spec=KernelCompileSpec.from_key(
                    "attention.isoindex.qsa.refine",
                    _COMPILE_VERSION,
                    (
                        ("lsb_bits", query.lsb_bits),
                        ("cache_nc", config.refine_cache_nc),
                    ),
                ),
            )
            tk = b12x_compile(
                IsoIndexTopK512ExpandKernel(),
                (d_i32, d_f32, d_i32, d_i32, d_i64, d_i64, d_i32, d_i32),
                Int32(1),
                Int64(2),
                Int64(1),
                Int64(2),
                Int32(64),
                stream,
                compile_spec=KernelCompileSpec.from_key(
                    "attention.isoindex.qsa.topk", _COMPILE_VERSION, ()
                ),
            )
            return {
                "prep": prep,
                "pass1": p1,
                "hist_thresh": th,
                "filter": flt,
                "refine": ref,
                "topk": tk,
            }

        from ._kernels_dsa import (
            DSABalancedRefineKernel,
            DSAFilterKernel,
            DSAHistThreshKernel,
            DSAPass1Kernel,
            DSAPrepFinalizeKernel,
            DSAPrepKernel,
            DSATopKExpandKernel,
        )

        h_idx = query.num_index_heads
        gs = query.group_size
        bg = query.budget_groups
        sw = query.signed_weights
        prep = b12x_compile(
            DSAPrepKernel(h_idx),
            (
                d_bf16,
                d_f32,
                d_f32,
                d_f32,
                d_f32,
                d_f32,
                d_f32,
                d_u8,
                d_f32,
                d_i32,
                d_i32,
                d_i32,
            ),
            Int32(1),
            stream,
            compile_spec=KernelCompileSpec.from_key(
                "attention.isoindex.dsa.prep", _COMPILE_VERSION, (("h_idx", h_idx),)
            ),
        )
        prep_fin = b12x_compile(
            DSAPrepFinalizeKernel(h_idx),
            (d_f32, d_u8, d_f32),
            Int32(1),
            stream,
            compile_spec=KernelCompileSpec.from_key(
                "attention.isoindex.dsa.prep_fin", _COMPILE_VERSION, (("h_idx", h_idx),)
            ),
        )
        p1 = b12x_compile(
            DSAPass1Kernel(h_idx, gs, bg, sw),
            (
                d_u32,
                d_u32,
                d_f32,
                d_u32,
                d_f16,
                d_i32,
                d_i64,
                d_i64,
                d_i32,
                d_u32,
                d_i32,
                d_i32,
            ),
            Int32(1),
            Int64(64),
            Int64(4),
            Int64(1),
            Int64(4),
            Int32(1),
            Float32(1.0),
            stream,
            compile_spec=KernelCompileSpec.from_key(
                "attention.isoindex.dsa.pass1",
                _COMPILE_VERSION,
                (("h_idx", h_idx), ("gs", gs), ("bg", bg), ("sw", sw)),
            ),
        )
        th = b12x_compile(
            DSAHistThreshKernel(bg, sw),
            (d_i32, d_i32, d_f32),
            Int32(1),
            stream,
            compile_spec=KernelCompileSpec.from_key(
                "attention.isoindex.dsa.hist_thresh",
                _COMPILE_VERSION,
                (("bg", bg), ("sw", sw)),
            ),
        )
        flt = b12x_compile(
            DSAFilterKernel(gs, bg),
            (d_u32, d_f32, d_i64, d_i64, d_i32, d_i32, d_i32, d_f32, d_i32),
            Int32(1),
            Int64(64),
            Int64(1),
            Int32(64),
            Int32(1),
            stream,
            compile_spec=KernelCompileSpec.from_key(
                "attention.isoindex.dsa.filter",
                _COMPILE_VERSION,
                (("gs", gs), ("bg", bg)),
            ),
        )
        ref = b12x_compile(
            DSABalancedRefineKernel(h_idx, query.lsb_bits),
            (
                d_i32,
                d_i32,
                d_f32,
                d_u32,
                d_f32,
                d_f32,
                d_u32,
                d_u32,
                d_f16,
                d_i32,
                d_i64,
                d_i32,
                d_f32,
            ),
            Int32(1),
            Int64(4),
            Int64(1),
            Int64(4),
            Int32(64),
            Int32(1),
            stream,
            compile_spec=KernelCompileSpec.from_key(
                "attention.isoindex.dsa.refine",
                _COMPILE_VERSION,
                (("h_idx", h_idx), ("lsb_bits", query.lsb_bits)),
            ),
        )
        tk = b12x_compile(
            DSATopKExpandKernel(bg, gs, sw),
            (d_i32, d_f32, d_i32, d_i32, d_i64, d_i64, d_i32, d_i32),
            Int32(1),
            Int64(4),
            Int64(1),
            Int64(4),
            Int32(64),
            stream,
            compile_spec=KernelCompileSpec.from_key(
                "attention.isoindex.dsa.topk",
                _COMPILE_VERSION,
                (("bg", bg), ("gs", gs), ("sw", sw)),
            ),
        )
        return {
            "prep": prep,
            "prep_fin": prep_fin,
            "pass1": p1,
            "hist_thresh": th,
            "filter": flt,
            "refine": ref,
            "topk": tk,
        }


@program_cache(scope="preparation")
def compile_isoindex_pack(lsb_bits: int, ordinal: int):
    from cutlass import Float32, Int32, Int64

    from ._kernels_qsa import IsoIndexPackKernel, dummy_ptrs

    if lsb_bits not in LSB_BITS:
        raise ValueError(f"lsb_bits must be in {LSB_BITS}")
    with torch.cuda.device(ordinal):
        from b12x._lib.utils.device import current_cuda_stream

        stream = current_cuda_stream()
        d_f32, d_bf16, d_f16, d_i32, d_i64, _, d_u8 = dummy_ptrs()
        out = {}
        for from_raw in (False, True):
            out[f"pack_raw_{int(from_raw)}"] = b12x_compile(
                IsoIndexPackKernel(lsb_bits=lsb_bits, from_raw=from_raw),
                (
                    d_bf16,
                    d_i64,
                    d_i32,
                    d_f32,
                    d_f32,
                    d_f32,
                    d_f32,
                    d_f32,
                    d_f32,
                    d_f32,
                    d_f32,
                    d_u8,
                    d_u8,
                    d_f16,
                ),
                Int32(1),
                Int64(PAGE_SIZE_GROUPS),
                Int64(64),
                Float32(1e-6),
                stream,
                compile_spec=KernelCompileSpec.from_key(
                    "attention.isoindex.pack",
                    _COMPILE_VERSION,
                    (("lsb_bits", lsb_bits), ("from_raw", from_raw)),
                ),
            )
        return out


def scratch_specs(
    query: IsoIndexQuery,
    device: torch.device,
) -> tuple[ScratchBufferSpec, ...]:
    b = query.max_batch
    g = query.max_groups
    h = query.num_index_heads
    specs: list[ScratchBufferSpec] = [
        ScratchBufferSpec(
            name="isoindex.q_tilde",
            shape=(b, h, D_IDX),
            dtype=torch.float32,
            device=device,
            alignment=16,
        ),
        ScratchBufferSpec(
            name="isoindex.q_fp8",
            shape=(b, h, D_IDX),
            dtype=torch.uint8,
            device=device,
            alignment=16,
        ),
        ScratchBufferSpec(
            name="isoindex.hist_L",
            shape=(b, HIST_BINS),
            dtype=torch.int32,
            device=device,
            alignment=16,
        ),
        ScratchBufferSpec(
            name="isoindex.hist_U",
            shape=(b, HIST_BINS),
            dtype=torch.int32,
            device=device,
            alignment=16,
        ),
        ScratchBufferSpec(
            name="isoindex.lu_scratch",
            shape=(b, g),
            dtype=torch.uint32,
            device=device,
            alignment=16,
        ),
        ScratchBufferSpec(
            name="isoindex.thresh",
            shape=(b, 2),
            dtype=torch.float32,
            device=device,
            alignment=16,
        ),
        ScratchBufferSpec(
            name="isoindex.surv_ids",
            shape=(b, g),
            dtype=torch.int32,
            device=device,
            alignment=16,
        ),
        ScratchBufferSpec(
            name="isoindex.cand_ids",
            shape=(b, g),
            dtype=torch.int32,
            device=device,
            alignment=16,
        ),
        ScratchBufferSpec(
            name="isoindex.cand_scores",
            shape=(b, g),
            dtype=torch.float32,
            device=device,
            alignment=16,
        ),
        ScratchBufferSpec(
            name="isoindex.counters",
            shape=(b, 2),
            dtype=torch.int32,
            device=device,
            alignment=16,
        ),
    ]
    if query.variant == "qsa":
        specs.append(
            ScratchBufferSpec(
                name="isoindex.q_meta",
                shape=(b, 28),
                dtype=torch.float32,
                device=device,
                alignment=16,
            )
        )
    else:
        meta_stride = 4 * h + 4 + (h * h if h <= 16 else 0)
        specs.append(
            ScratchBufferSpec(
                name="isoindex.q_meta",
                shape=(b, meta_stride),
                dtype=torch.float32,
                device=device,
                alignment=16,
            )
        )
        specs.append(
            ScratchBufferSpec(
                name="isoindex.q_fp8_T",
                shape=(b, D_IDX, max(4, h)),
                dtype=torch.uint8,
                device=device,
                alignment=16,
            )
        )
    return tuple(specs)


def _slice_scratch(buf: torch.Tensor, spec: ScratchBufferSpec) -> torch.Tensor:
    if buf.device != spec.device or not buf.is_contiguous():
        raise ValueError(f"{spec.name} scratch device/contiguity mismatch")
    if buf.numel() * buf.element_size() < spec.nbytes or buf.data_ptr() % 16:
        raise ValueError(f"{spec.name} scratch too small or unaligned")
    return (
        buf.view(torch.uint8)
        .reshape(-1)[: spec.nbytes]
        .view(spec.dtype)
        .view(spec.shape)
    )


def _unpack_scratch(
    scratch, specs: tuple[ScratchBufferSpec, ...]
) -> dict[str, torch.Tensor]:
    if not scratch:
        return {
            spec.name: torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
            for spec in specs
        }
    if len(scratch) != len(specs):
        raise ValueError(f"Expected {len(specs)} scratch buffers, got {len(scratch)}")
    return {
        spec.name: _slice_scratch(buf, spec)
        for buf, spec in zip(scratch, specs, strict=True)
    }


def _storage_span(tensor: torch.Tensor) -> tuple[int, int] | None:
    if tensor.numel() == 0:
        return None
    start = int(tensor.data_ptr())
    max_offset = 0
    for dim_size, stride in zip(tensor.shape, tensor.stride(), strict=True):
        if dim_size > 1:
            max_offset += (int(dim_size) - 1) * abs(int(stride))
    end = start + (max_offset + 1) * tensor.element_size()
    return (start, end)


def _check_no_alias(
    out_name: str,
    out_tensor: torch.Tensor,
    operands: tuple[tuple[str, torch.Tensor | None], ...],
) -> None:
    out_span = _storage_span(out_tensor)
    if out_span is None:
        return
    o_lo, o_hi = out_span
    for op_name, op_tensor in operands:
        if op_tensor is None or op_tensor.device != out_tensor.device:
            continue
        op_span = _storage_span(op_tensor)
        if op_span is None:
            continue
        if o_lo < op_span[1] and op_span[0] < o_hi:
            raise ValueError(f"{out_name} must not alias {op_name}")


def _check_tensor(
    name: str, t: torch.Tensor, *, device: torch.device, dtype: torch.dtype
) -> None:
    if t.requires_grad:
        raise ValueError(f"{name} must not require grad")
    if t.device != device or t.dtype != dtype or not t.is_contiguous():
        raise ValueError(
            f"{name} must be contiguous {dtype} on {device}, got {t.dtype} on {t.device}"
        )


@dataclass(frozen=True)
class Binding:
    """Bound tensors for one prepared IsoIndex Stage-1 selection invocation."""

    plan: Plan
    pool: IsoIndexPagedPool
    gauge: IsoIndexGauge
    index_query: torch.Tensor
    comp_block_table: torch.Tensor
    query_positions: torch.Tensor
    sequence_lengths: torch.Tensor
    selected_positions: torch.Tensor
    ws: dict[str, torch.Tensor]
    head_weights: torch.Tensor | None = None
    request_ids: torch.Tensor | None = None
    q_norm_w: torch.Tensor | None = None
    rope_cos: torch.Tensor | None = None
    rope_sin: torch.Tensor | None = None
    z_param: float = 1.0
    rms_eps: float = 1e-6


@dataclass(frozen=True)
class PreparedIsoIndex:
    query: IsoIndexQuery
    config: IsoIndexConfig
    device: torch.device
    select_programs: dict
    pack_programs: dict | None
    lut: torch.Tensor
    sub_thresh: torch.Tensor
    dummy_f32: torch.Tensor
    dummy_i64: torch.Tensor
    identity_req_ids: torch.Tensor

    def scratch_specs(self) -> tuple[ScratchBufferSpec, ...]:
        return scratch_specs(self.query, self.device)

    def bind(
        self,
        *,
        plan: Plan,
        scratch=(),
        pool: IsoIndexPagedPool,
        gauge: IsoIndexGauge,
        index_query: torch.Tensor,
        comp_block_table: torch.Tensor,
        query_positions: torch.Tensor,
        sequence_lengths: torch.Tensor,
        selected_positions: torch.Tensor,
        head_weights: torch.Tensor | None = None,
        request_ids: torch.Tensor | None = None,
        q_norm_w: torch.Tensor | None = None,
        rope_cos: torch.Tensor | None = None,
        rope_sin: torch.Tensor | None = None,
        z_param: float = 1.0,
        rms_eps: float = 1e-6,
    ) -> Binding:
        query = self.query
        dev = self.device
        if not isinstance(pool, IsoIndexPagedPool):
            raise TypeError("pool must be IsoIndexPagedPool")
        if pool.device != dev or pool.lsb_bits != query.lsb_bits:
            raise ValueError("pool device or lsb_bits does not match plan")
        if not isinstance(gauge, IsoIndexGauge) or gauge.mu_k_nope.device != dev:
            raise ValueError("gauge must be an IsoIndexGauge on plan device")
        _check_tensor("index_query", index_query, device=dev, dtype=torch.bfloat16)
        if index_query.ndim != 3 or index_query.shape[1:] != (
            query.num_index_heads,
            D_IDX,
        ):
            raise ValueError(
                f"index_query must have shape (B, {query.num_index_heads}, {D_IDX})"
            )
        b = int(index_query.shape[0])
        if not (1 <= b <= query.max_batch):
            raise ValueError(f"batch={b} exceeds max_batch={query.max_batch}")
        _check_tensor(
            "comp_block_table", comp_block_table, device=dev, dtype=torch.int32
        )
        _check_tensor("query_positions", query_positions, device=dev, dtype=torch.int64)
        _check_tensor(
            "sequence_lengths", sequence_lengths, device=dev, dtype=torch.int32
        )
        _check_tensor(
            "selected_positions", selected_positions, device=dev, dtype=torch.int32
        )
        if (
            comp_block_table.ndim != 2
            or comp_block_table.shape[0] <= 0
            or comp_block_table.shape[1] <= 0
        ):
            raise ValueError(
                f"comp_block_table must be non-empty 2D, got {tuple(comp_block_table.shape)}"
            )
        if request_ids is None and comp_block_table.shape[0] < b:
            raise ValueError(
                f"comp_block_table rows ({comp_block_table.shape[0]}) < batch ({b})"
            )
        if (
            sequence_lengths.ndim != 1
            or sequence_lengths.shape[0] != comp_block_table.shape[0]
        ):
            raise ValueError(
                f"sequence_lengths must have shape ({comp_block_table.shape[0]},), got {tuple(sequence_lengths.shape)}"
            )
        if query_positions.shape != (b,):
            raise ValueError(f"query_positions must have shape ({b},)")
        if selected_positions.shape != (b, query.selection_width):
            raise ValueError(
                f"selected_positions must have shape ({b}, {query.selection_width})"
            )
        if request_ids is not None:
            _check_tensor("request_ids", request_ids, device=dev, dtype=torch.int64)
            if request_ids.shape != (b,):
                raise ValueError(f"request_ids must have shape ({b},)")
        if query.variant == "dsa":
            if head_weights is None:
                raise ValueError("head_weights is required for variant='dsa'")
            _check_tensor("head_weights", head_weights, device=dev, dtype=torch.float32)
            if head_weights.shape != (b, query.num_index_heads):
                raise ValueError(
                    f"head_weights must have shape ({b}, {query.num_index_heads})"
                )
        if query.apply_norm_rope:
            if q_norm_w is None or rope_cos is None or rope_sin is None:
                raise ValueError(
                    "apply_norm_rope=True requires q_norm_w, rope_cos, rope_sin"
                )
            _check_tensor("q_norm_w", q_norm_w, device=dev, dtype=torch.float32)
            if q_norm_w.shape != (D_IDX,):
                raise ValueError(
                    f"q_norm_w must have shape ({D_IDX},), got {tuple(q_norm_w.shape)}"
                )
            _check_tensor("rope_cos", rope_cos, device=dev, dtype=torch.float32)
            _check_tensor("rope_sin", rope_sin, device=dev, dtype=torch.float32)
            if rope_cos.ndim != 2 or rope_cos.shape[0] <= 0 or rope_cos.shape[1] != 32:
                raise ValueError(
                    f"rope_cos must have shape (max_seq > 0, 32), got {tuple(rope_cos.shape)}"
                )
            if rope_sin.shape != rope_cos.shape:
                raise ValueError(
                    f"rope_sin shape {tuple(rope_sin.shape)} must match rope_cos {tuple(rope_cos.shape)}"
                )

        ws = _unpack_scratch(scratch, self.scratch_specs())
        read_operands = (
            ("index_query", index_query),
            ("pool.msb_u8", pool.msb_u8),
            ("pool.lsb_u8", pool.lsb_u8),
            ("pool.scale_s2", pool.scale_s2),
            ("comp_block_table", comp_block_table),
            ("query_positions", query_positions),
            ("sequence_lengths", sequence_lengths),
            ("head_weights", head_weights),
            ("request_ids", request_ids),
            ("q_norm_w", q_norm_w),
            ("rope_cos", rope_cos),
            ("rope_sin", rope_sin),
            ("gauge.mu_k_nope", gauge.mu_k_nope),
            ("gauge.gq_rope", gauge.gq_rope),
            ("gauge.gk_rope", gauge.gk_rope),
            ("gauge.GQ_nope", gauge.GQ_nope),
            ("gauge.GK_nope", gauge.GK_nope),
            ("gauge.rad128", gauge.rad128),
        )
        writables = (
            ("selected_positions", selected_positions),
            *tuple((f"scratch[{k}]", v) for k, v in ws.items()),
        )
        for idx, (w_name, w_tensor) in enumerate(writables):
            _check_no_alias(w_name, w_tensor, read_operands + writables[idx + 1 :])
        return Binding(
            plan=plan,
            pool=pool,
            gauge=gauge,
            index_query=index_query,
            comp_block_table=comp_block_table,
            query_positions=query_positions,
            sequence_lengths=sequence_lengths,
            selected_positions=selected_positions,
            ws=ws,
            head_weights=head_weights,
            request_ids=request_ids,
            q_norm_w=q_norm_w,
            rope_cos=rope_cos,
            rope_sin=rope_sin,
            z_param=float(z_param),
            rms_eps=float(rms_eps),
        )

    def run(self, binding: Binding) -> torch.Tensor:
        from cutlass import BFloat16, Float16, Float32, Int32, Int64, Uint8, Uint32

        from ._kernels_qsa import tensor_ptr
        from b12x.preparation import get_active_sm_count

        query = self.query
        cfg = self.config
        b = int(binding.index_query.shape[0])
        max_g = query.max_groups
        num_reqs = int(binding.comp_block_table.shape[0])
        table_stride = int(binding.comp_block_table.shape[1])
        num_pages = int(binding.pool.num_pages)
        req_ids = (
            self.identity_req_ids[:b]
            if binding.request_ids is None
            else binding.request_ids
        )
        ws = binding.ws
        q_fp8_u32 = ws["isoindex.q_fp8"].view(torch.uint32)
        progs = self.select_programs

        with torch.cuda.device(self.device):
            from b12x._lib.utils.device import current_cuda_stream

            stream = current_cuda_stream()
            sm_cnt = max(1, int(get_active_sm_count(self.device, stream=stream)))
            ctas_p1, ctas_flt, ctas_ref = resolve_ctas(
                variant=query.variant,
                batch=b,
                max_groups=max_g,
                num_sms=sm_cnt,
                config=cfg,
                num_index_heads=query.num_index_heads,
                lsb_bits=query.lsb_bits,
            )
            if query.variant == "qsa":
                qw = self.dummy_f32 if binding.q_norm_w is None else binding.q_norm_w
                rc = self.dummy_f32 if binding.rope_cos is None else binding.rope_cos
                rs = self.dummy_f32 if binding.rope_sin is None else binding.rope_sin
                rope_rows = (
                    0 if binding.rope_cos is None else int(binding.rope_cos.shape[0])
                )
                run_compiled(
                    progs["prep"],
                    (
                        (
                            tensor_ptr(binding.index_query, BFloat16),
                            tensor_ptr(binding.query_positions, Int64),
                            tensor_ptr(qw, Float32),
                            tensor_ptr(rc, Float32),
                            tensor_ptr(rs, Float32),
                            tensor_ptr(binding.gauge.mu_k_nope, Float32),
                            tensor_ptr(binding.gauge.gq_rope, Float32),
                            tensor_ptr(binding.gauge.GQ_nope, Float32),
                            tensor_ptr(binding.gauge.rad128, Float32),
                            tensor_ptr(ws["isoindex.q_tilde"], Float32),
                            tensor_ptr(ws["isoindex.q_fp8"], Uint8),
                            tensor_ptr(ws["isoindex.q_meta"], Float32),
                            tensor_ptr(ws["isoindex.hist_L"], Int32),
                            tensor_ptr(ws["isoindex.hist_U"], Int32),
                            tensor_ptr(ws["isoindex.counters"], Int32),
                        ),
                        Int32(b),
                        Int64(rope_rows),
                        Float32(binding.rms_eps),
                        stream,
                    ),
                )
                run_compiled(
                    progs["pass1"],
                    (
                        (
                            tensor_ptr(q_fp8_u32, Uint32),
                            tensor_ptr(ws["isoindex.q_meta"], Float32),
                            tensor_ptr(binding.pool.msb_u32, Uint32),
                            tensor_ptr(binding.pool.scale_s2, Float16),
                            tensor_ptr(binding.comp_block_table, Int32),
                            tensor_ptr(req_ids, Int64),
                            tensor_ptr(binding.query_positions, Int64),
                            tensor_ptr(binding.sequence_lengths, Int32),
                            tensor_ptr(ws["isoindex.lu_scratch"], Uint32),
                            tensor_ptr(ws["isoindex.hist_L"], Int32),
                            tensor_ptr(ws["isoindex.hist_U"], Int32),
                        ),
                        Int32(b),
                        Int64(max_g),
                        Int64(table_stride),
                        Int64(num_reqs),
                        Int64(num_pages),
                        Int32(ctas_p1),
                        Float32(binding.z_param),
                        stream,
                    ),
                )
                run_compiled(
                    progs["hist_thresh"],
                    (
                        (
                            tensor_ptr(ws["isoindex.hist_L"], Int32),
                            tensor_ptr(ws["isoindex.hist_U"], Int32),
                            tensor_ptr(ws["isoindex.thresh"], Float32),
                        ),
                        Int32(b),
                        stream,
                    ),
                )
                run_compiled(
                    progs["filter"],
                    (
                        (
                            tensor_ptr(ws["isoindex.lu_scratch"], Uint32),
                            tensor_ptr(ws["isoindex.thresh"], Float32),
                            tensor_ptr(req_ids, Int64),
                            tensor_ptr(binding.query_positions, Int64),
                            tensor_ptr(binding.sequence_lengths, Int32),
                            tensor_ptr(ws["isoindex.surv_ids"], Int32),
                            tensor_ptr(ws["isoindex.cand_ids"], Int32),
                            tensor_ptr(ws["isoindex.cand_scores"], Float32),
                            tensor_ptr(ws["isoindex.counters"], Int32),
                        ),
                        Int32(b),
                        Int64(max_g),
                        Int64(num_reqs),
                        Int32(max_g),
                        Int32(ctas_flt),
                        stream,
                    ),
                )
                run_compiled(
                    progs["refine"],
                    (
                        (
                            tensor_ptr(ws["isoindex.surv_ids"], Int32),
                            tensor_ptr(ws["isoindex.counters"], Int32),
                            tensor_ptr(ws["isoindex.q_tilde"], Float32),
                            tensor_ptr(ws["isoindex.q_meta"], Float32),
                            tensor_ptr(self.lut, Float32),
                            tensor_ptr(binding.pool.msb_u32, Uint32),
                            tensor_ptr(binding.pool.lsb_u32, Uint32),
                            tensor_ptr(binding.pool.scale_s2, Float16),
                            tensor_ptr(binding.comp_block_table, Int32),
                            tensor_ptr(req_ids, Int64),
                            tensor_ptr(ws["isoindex.cand_ids"], Int32),
                            tensor_ptr(ws["isoindex.cand_scores"], Float32),
                        ),
                        Int32(b),
                        Int64(table_stride),
                        Int64(num_reqs),
                        Int64(num_pages),
                        Int32(max_g),
                        Int32(ctas_ref),
                        stream,
                    ),
                )
                run_compiled(
                    progs["topk"],
                    (
                        (
                            tensor_ptr(ws["isoindex.cand_ids"], Int32),
                            tensor_ptr(ws["isoindex.cand_scores"], Float32),
                            tensor_ptr(ws["isoindex.counters"], Int32),
                            tensor_ptr(binding.comp_block_table, Int32),
                            tensor_ptr(req_ids, Int64),
                            tensor_ptr(binding.query_positions, Int64),
                            tensor_ptr(binding.sequence_lengths, Int32),
                            tensor_ptr(binding.selected_positions, Int32),
                        ),
                        Int32(b),
                        Int64(table_stride),
                        Int64(num_reqs),
                        Int64(num_pages),
                        Int32(max_g),
                        stream,
                    ),
                )
            else:
                q_fp8_T_u32 = ws["isoindex.q_fp8_T"].view(torch.uint32)
                assert binding.head_weights is not None
                run_compiled(
                    progs["prep"],
                    (
                        (
                            tensor_ptr(binding.index_query, BFloat16),
                            tensor_ptr(binding.head_weights, Float32),
                            tensor_ptr(binding.gauge.mu_k_nope, Float32),
                            tensor_ptr(binding.gauge.gq_rope, Float32),
                            tensor_ptr(binding.gauge.GQ_nope, Float32),
                            tensor_ptr(binding.gauge.rad128, Float32),
                            tensor_ptr(ws["isoindex.q_tilde"], Float32),
                            tensor_ptr(ws["isoindex.q_fp8"], Uint8),
                            tensor_ptr(ws["isoindex.q_meta"], Float32),
                            tensor_ptr(ws["isoindex.hist_L"], Int32),
                            tensor_ptr(ws["isoindex.hist_U"], Int32),
                            tensor_ptr(ws["isoindex.counters"], Int32),
                        ),
                        Int32(b),
                        stream,
                    ),
                )
                run_compiled(
                    progs["prep_fin"],
                    (
                        (
                            tensor_ptr(ws["isoindex.q_tilde"], Float32),
                            tensor_ptr(ws["isoindex.q_fp8_T"], Uint8),
                            tensor_ptr(ws["isoindex.q_meta"], Float32),
                        ),
                        Int32(b),
                        stream,
                    ),
                )
                run_compiled(
                    progs["pass1"],
                    (
                        (
                            tensor_ptr(q_fp8_u32, Uint32),
                            tensor_ptr(q_fp8_T_u32, Uint32),
                            tensor_ptr(ws["isoindex.q_meta"], Float32),
                            tensor_ptr(binding.pool.msb_u32, Uint32),
                            tensor_ptr(binding.pool.scale_s2, Float16),
                            tensor_ptr(binding.comp_block_table, Int32),
                            tensor_ptr(req_ids, Int64),
                            tensor_ptr(binding.query_positions, Int64),
                            tensor_ptr(binding.sequence_lengths, Int32),
                            tensor_ptr(ws["isoindex.lu_scratch"], Uint32),
                            tensor_ptr(ws["isoindex.hist_L"], Int32),
                            tensor_ptr(ws["isoindex.hist_U"], Int32),
                        ),
                        Int32(b),
                        Int64(max_g),
                        Int64(table_stride),
                        Int64(num_reqs),
                        Int64(num_pages),
                        Int32(ctas_p1),
                        Float32(binding.z_param),
                        stream,
                    ),
                )
                run_compiled(
                    progs["hist_thresh"],
                    (
                        (
                            tensor_ptr(ws["isoindex.hist_L"], Int32),
                            tensor_ptr(ws["isoindex.hist_U"], Int32),
                            tensor_ptr(ws["isoindex.thresh"], Float32),
                        ),
                        Int32(b),
                        stream,
                    ),
                )
                run_compiled(
                    progs["filter"],
                    (
                        (
                            tensor_ptr(ws["isoindex.lu_scratch"], Uint32),
                            tensor_ptr(ws["isoindex.thresh"], Float32),
                            tensor_ptr(req_ids, Int64),
                            tensor_ptr(binding.query_positions, Int64),
                            tensor_ptr(binding.sequence_lengths, Int32),
                            tensor_ptr(ws["isoindex.surv_ids"], Int32),
                            tensor_ptr(ws["isoindex.cand_ids"], Int32),
                            tensor_ptr(ws["isoindex.cand_scores"], Float32),
                            tensor_ptr(ws["isoindex.counters"], Int32),
                        ),
                        Int32(b),
                        Int64(max_g),
                        Int64(num_reqs),
                        Int32(max_g),
                        Int32(ctas_flt),
                        stream,
                    ),
                )
                run_compiled(
                    progs["refine"],
                    (
                        (
                            tensor_ptr(ws["isoindex.surv_ids"], Int32),
                            tensor_ptr(ws["isoindex.counters"], Int32),
                            tensor_ptr(ws["isoindex.q_tilde"], Float32),
                            tensor_ptr(q_fp8_u32, Uint32),
                            tensor_ptr(ws["isoindex.q_meta"], Float32),
                            tensor_ptr(self.lut, Float32),
                            tensor_ptr(binding.pool.msb_u32, Uint32),
                            tensor_ptr(binding.pool.lsb_u32, Uint32),
                            tensor_ptr(binding.pool.scale_s2, Float16),
                            tensor_ptr(binding.comp_block_table, Int32),
                            tensor_ptr(req_ids, Int64),
                            tensor_ptr(ws["isoindex.cand_ids"], Int32),
                            tensor_ptr(ws["isoindex.cand_scores"], Float32),
                        ),
                        Int32(b),
                        Int64(table_stride),
                        Int64(num_reqs),
                        Int64(num_pages),
                        Int32(max_g),
                        Int32(ctas_ref),
                        stream,
                    ),
                )
                run_compiled(
                    progs["topk"],
                    (
                        (
                            tensor_ptr(ws["isoindex.cand_ids"], Int32),
                            tensor_ptr(ws["isoindex.cand_scores"], Float32),
                            tensor_ptr(ws["isoindex.counters"], Int32),
                            tensor_ptr(binding.comp_block_table, Int32),
                            tensor_ptr(req_ids, Int64),
                            tensor_ptr(binding.query_positions, Int64),
                            tensor_ptr(binding.sequence_lengths, Int32),
                            tensor_ptr(binding.selected_positions, Int32),
                        ),
                        Int32(b),
                        Int64(table_stride),
                        Int64(num_reqs),
                        Int64(num_pages),
                        Int32(max_g),
                        stream,
                    ),
                )
        return binding.selected_positions

    def pack_groups(
        self,
        *,
        pool: IsoIndexPagedPool,
        gauge: IsoIndexGauge,
        k_in: torch.Tensor,
        slot_mapping: torch.Tensor,
        from_raw: bool = False,
        group_pos: torch.Tensor | None = None,
        k_norm_w: torch.Tensor | None = None,
        rope_cos: torch.Tensor | None = None,
        rope_sin: torch.Tensor | None = None,
        rms_eps: float = 1e-6,
    ) -> None:
        from cutlass import BFloat16, Float16, Float32, Int32, Int64, Uint8

        from ._kernels_qsa import tensor_ptr

        if self.pack_programs is None:
            raise ValueError("Pack kernels not compiled; set Caps(include_pack=True)")
        dev = self.device
        if slot_mapping.ndim != 1:
            raise ValueError("slot_mapping must be 1D")
        n_groups = int(slot_mapping.shape[0])
        if n_groups == 0:
            return
        if pool.device != dev or pool.lsb_bits != self.query.lsb_bits:
            raise ValueError("pool device or lsb_bits mismatch")
        if gauge.mu_k_nope.device != dev:
            raise ValueError("gauge device mismatch")
        _check_tensor("k_in", k_in, device=dev, dtype=torch.bfloat16)
        _check_tensor("slot_mapping", slot_mapping, device=dev, dtype=torch.int32)
        if from_raw:
            if self.query.group_size != 4:
                raise ValueError(
                    f"from_raw=True requires group_size=4, got {self.query.group_size}"
                )
            if k_in.shape != (n_groups, 4, D_IDX):
                raise ValueError(f"k_in shape must be ({n_groups}, 4, {D_IDX})")
            if (
                group_pos is None
                or k_norm_w is None
                or rope_cos is None
                or rope_sin is None
            ):
                raise ValueError(
                    "from_raw=True requires group_pos, k_norm_w, rope_cos, rope_sin"
                )
            _check_tensor("group_pos", group_pos, device=dev, dtype=torch.int64)
            if group_pos.shape != (n_groups,):
                raise ValueError(f"group_pos shape must be ({n_groups},)")
            _check_tensor("k_norm_w", k_norm_w, device=dev, dtype=torch.float32)
            if k_norm_w.shape != (D_IDX,):
                raise ValueError(f"k_norm_w shape must be ({D_IDX},)")
            _check_tensor("rope_cos", rope_cos, device=dev, dtype=torch.float32)
            if rope_cos.ndim != 2 or rope_cos.shape[0] <= 0 or rope_cos.shape[1] != 32:
                raise ValueError("rope_cos must have shape (max_seq > 0, 32)")
            _check_tensor("rope_sin", rope_sin, device=dev, dtype=torch.float32)
            if rope_sin.ndim != 2 or rope_sin.shape[1] != 32:
                raise ValueError("rope_sin must have shape (max_seq, 32)")
            if rope_sin.shape != rope_cos.shape:
                raise ValueError("rope_sin shape must match rope_cos shape")
        elif k_in.shape != (n_groups, D_IDX):
            raise ValueError(f"k_in shape must be ({n_groups}, {D_IDX})")

        gp = self.dummy_i64 if group_pos is None else group_pos
        kw = self.dummy_f32 if k_norm_w is None else k_norm_w
        rc = self.dummy_f32 if rope_cos is None else rope_cos
        rs = self.dummy_f32 if rope_sin is None else rope_sin
        num_slots = Int64(pool.num_pages * PAGE_SIZE_GROUPS)
        rope_rows = Int64(0 if rope_cos is None else int(rope_cos.shape[0]))
        with torch.cuda.device(dev):
            from b12x._lib.utils.device import current_cuda_stream

            stream = current_cuda_stream()
            run_compiled(
                self.pack_programs[f"pack_raw_{int(from_raw)}"],
                (
                    (
                        tensor_ptr(k_in, BFloat16),
                        tensor_ptr(gp, Int64),
                        tensor_ptr(slot_mapping, Int32),
                        tensor_ptr(kw, Float32),
                        tensor_ptr(rc, Float32),
                        tensor_ptr(rs, Float32),
                        tensor_ptr(gauge.mu_k_nope, Float32),
                        tensor_ptr(gauge.gk_rope, Float32),
                        tensor_ptr(gauge.GK_nope, Float32),
                        tensor_ptr(gauge.rad128, Float32),
                        tensor_ptr(self.sub_thresh, Float32),
                        tensor_ptr(pool.msb_u8, Uint8),
                        tensor_ptr(pool.lsb_u8, Uint8),
                        tensor_ptr(pool.scale_s2, Float16),
                    ),
                    Int32(n_groups),
                    num_slots,
                    rope_rows,
                    Float32(float(rms_eps)),
                    stream,
                ),
            )


def make_plan(caps, *, invocation=None, override=None) -> Plan:
    from .api import Caps

    if not isinstance(caps, Caps):
        raise TypeError("caps must be isoindex.Caps")
    if invocation:
        raise ValueError("isoindex declarations carry no invocation metadata")
    device = torch.device(caps.device)
    if device.type != "cuda":
        raise ValueError(f"isoindex requires a CUDA device, got {device}")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())

    query = IsoIndexQuery(
        variant=str(caps.variant),
        num_index_heads=int(caps.num_index_heads),
        group_size=int(caps.group_size),
        budget_groups=int(caps.budget_groups),
        lsb_bits=int(caps.lsb_bits),
        max_batch=int(caps.max_batch),
        max_groups=int(caps.max_groups),
        signed_weights=bool(caps.signed_weights),
        apply_norm_rope=bool(caps.apply_norm_rope),
        include_pack=bool(caps.include_pack),
    )
    validate_query(query)
    if override is not None:
        validate_config(query, override)
    # Use max_batch=4 so canonical compile queries satisfy validate_config for pass1_quad=True as well.
    compile_query = replace(
        query,
        max_batch=4,
        max_groups=1,
        include_pack=False,
        autotune_effort="default",
    )
    compile_query_payload = FrozenMapping(TUNING.encode_query(compile_query))

    def _compile_config_payload(config: IsoIndexConfig) -> FrozenMapping:
        # Wave multipliers are runtime launch knobs and do not alter compiled cubins.
        return FrozenMapping(
            IsoIndexConfig(
                pass1_quad=config.pass1_quad,
                filter_vec4=config.filter_vec4,
                refine_cache_nc=config.refine_cache_nc,
            ).to_dict()
        )

    def jobs(config: IsoIndexConfig, detected):
        del detected
        out = [
            CompileJob.create(
                "b12x.attention.isoindex._preparation:compile_isoindex_select",
                compile_query_payload,
                _compile_config_payload(config),
                CompileJob.DEVICE_ORDINAL,
            )
        ]
        if query.include_pack:
            out.append(
                CompileJob.create(
                    "b12x.attention.isoindex._preparation:compile_isoindex_pack",
                    query.lsb_bits,
                    CompileJob.DEVICE_ORDINAL,
                )
            )
        return tuple(out)

    def mem_reqs(config: IsoIndexConfig, detected):
        del config
        return MemoryRequirements(
            scratch=scratch_specs(query, torch.device("cuda", detected.ordinal))
        )

    def materialize(selection, detected):
        cfg = selection.config
        sel_progs = compile_isoindex_select(
            compile_query_payload,
            _compile_config_payload(cfg),
            detected.ordinal,
        )
        load_programs(sel_progs)
        pack_progs = None
        if query.include_pack:
            pack_progs = compile_isoindex_pack(query.lsb_bits, detected.ordinal)
            load_programs(pack_progs)
        dev = torch.device("cuda", detected.ordinal)
        lut_cpu, sub_cpu = compute_nested_tables_cpu(query.lsb_bits)
        lut = allocate_constant(lut_cpu.shape, dtype=torch.float32, device=dev)
        lut.copy_(lut_cpu)
        sub_t = allocate_constant(sub_cpu.shape, dtype=torch.float32, device=dev)
        sub_t.copy_(sub_cpu)
        dummy_f32 = allocate_constant((D_IDX,), dtype=torch.float32, device=dev).zero_()
        dummy_i64 = allocate_constant((1,), dtype=torch.int64, device=dev).zero_()
        id_req = allocate_constant((query.max_batch,), dtype=torch.int64, device=dev)
        id_req.copy_(torch.arange(query.max_batch, dtype=torch.int64))
        state = PreparedIsoIndex(
            query=query,
            config=cfg,
            device=dev,
            select_programs=sel_progs,
            pack_programs=pack_progs,
            lut=lut,
            sub_thresh=sub_t,
            dummy_f32=dummy_f32,
            dummy_i64=dummy_i64,
            identity_req_ids=id_req,
        )
        all_progs = list(sel_progs.values())
        if pack_progs is not None:
            all_progs.extend(pack_progs.values())
        return attach_programs(state, *all_progs)

    bench_lock = threading.Lock()
    bench_state: dict[str, object] = {"refs": 0, "fixture": None}
    plan_holder: list[Plan | None] = [None]

    def benchmark_call(state: PreparedIsoIndex) -> PreparedCall:
        dev = state.device
        with bench_lock:
            fixture = bench_state["fixture"]
            if fixture is None:
                b = query.max_batch
                n_groups = min(query.max_groups, 4096)
                n_pages = max(1, (n_groups + PAGE_SIZE_GROUPS - 1) // PAGE_SIZE_GROUPS)
                pool = IsoIndexPagedPool.allocate(n_pages, query.lsb_bits, dev)
                gen = torch.Generator(device=dev).manual_seed(23)
                pool.msb_u8.copy_(
                    torch.randint(
                        0,
                        256,
                        pool.msb_u8.shape,
                        device=dev,
                        dtype=torch.uint8,
                        generator=gen,
                    )
                )
                pool.lsb_u8.copy_(
                    torch.randint(
                        0,
                        256,
                        pool.lsb_u8.shape,
                        device=dev,
                        dtype=torch.uint8,
                        generator=gen,
                    )
                )
                pool.scale_s2.fill_(0.25)
                gauge = IsoIndexGauge.identity(dev)
                iq_seed = torch.randn(
                    (b, query.num_index_heads, D_IDX),
                    device=dev,
                    dtype=torch.bfloat16,
                    generator=gen,
                )
                iq = iq_seed.clone()
                hw = (
                    torch.ones(
                        (b, query.num_index_heads), device=dev, dtype=torch.float32
                    )
                    if query.variant == "dsa"
                    else None
                )
                bt = (
                    torch.arange(n_pages, device=dev, dtype=torch.int32)
                    .unsqueeze(0)
                    .expand(b, -1)
                    .contiguous()
                )
                seqlen = n_groups * query.group_size
                qpos = torch.full((b,), seqlen - 1, device=dev, dtype=torch.int64)
                seqlens = torch.full((b,), seqlen, device=dev, dtype=torch.int32)
                out_pos = torch.empty(
                    (b, query.selection_width), device=dev, dtype=torch.int32
                )
                if query.apply_norm_rope:
                    q_norm_w = torch.zeros((D_IDX,), device=dev, dtype=torch.float32)
                    rope_cos = torch.ones((seqlen, 32), device=dev, dtype=torch.float32)
                    rope_sin = torch.zeros(
                        (seqlen, 32), device=dev, dtype=torch.float32
                    )
                else:
                    q_norm_w = None
                    rope_cos = None
                    rope_sin = None
                fixture = (
                    pool,
                    gauge,
                    iq_seed,
                    iq,
                    hw,
                    bt,
                    qpos,
                    seqlens,
                    out_pos,
                    q_norm_w,
                    rope_cos,
                    rope_sin,
                )
                bench_state["fixture"] = fixture
            bench_state["refs"] = int(bench_state["refs"]) + 1

        (
            pool,
            gauge,
            iq_seed,
            iq,
            hw,
            bt,
            qpos,
            seqlens,
            out_pos,
            q_norm_w,
            rope_cos,
            rope_sin,
        ) = fixture
        ws_bufs = tuple(
            torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
            for spec in state.scratch_specs()
        )
        binding = state.bind(
            plan=plan_holder[0],
            scratch=ws_bufs,
            pool=pool,
            gauge=gauge,
            index_query=iq,
            head_weights=hw,
            comp_block_table=bt,
            query_positions=qpos,
            sequence_lengths=seqlens,
            selected_positions=out_pos,
            q_norm_w=q_norm_w,
            rope_cos=rope_cos,
            rope_sin=rope_sin,
        )
        closed = False

        def close() -> None:
            nonlocal closed
            if closed:
                return
            closed = True
            with bench_lock:
                refs = int(bench_state["refs"]) - 1
                bench_state["refs"] = max(0, refs)
                if refs <= 0:
                    bench_state["fixture"] = None

        return PreparedCall(
            run=lambda: state.run(binding),
            output=out_pos,
            produce=lambda: iq.copy_(iq_seed),
            close=close,
            priming_owners=ws_bufs,
        )

    plan_obj = Plan(
        contract=TUNING,
        query=query,
        invocation=FrozenMapping(),
        override=override,
        _device=device,
        _compile_jobs=jobs,
        _memory_requirements=mem_reqs,
        _materialize=materialize,
        _benchmark_call=benchmark_call,
    )
    plan_holder[0] = plan_obj
    return plan_obj
