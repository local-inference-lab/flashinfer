"""Prepared native Trellis dense declarations and dispatch."""

from __future__ import annotations

import copy
import weakref
from dataclasses import dataclass, replace
import torch

from b12x._lib.compile_plan import load_programs
from b12x._lib.compile_pool import CompileJob
from b12x._lib.program_cache import program_cache
from b12x._lib.scratch import scratch_buffer_spec
from b12x.preparation import (
    FrozenMapping,
    MemoryRequirements,
    PersistentMemory,
    Plan,
    current_plan,
    plan_from_handle,
    require_prepared,
    validate_fake_plan_handle,
)
from b12x.preparation._tracing import safe_data_ptr
from b12x.moe._shared.kernels.w4a16.prepare import PreparedTrellis256DenseWeight
from b12x.moe._shared.trellis_codebooks import normalize_trellis_bits
from ._tuning import TUNING, TrellisConfig, TrellisQuery

_INTERNAL_C_TMPS = weakref.WeakValueDictionary()


def _supplied_hadamard_128(hadamard_128):
    """Return the callable a supplied Hadamard-128 override exposes, or None."""
    if hadamard_128 is None:
        return None
    if callable(hadamard_128):
        return hadamard_128
    return getattr(hadamard_128, "had_r_128", None)


def _is_in_tree_hadamard_128(supplied) -> bool:
    """Whether a resolved Hadamard-128 callable is the in-tree kernel."""
    return bool(getattr(supplied, "_b12x_in_tree_hadamard_128", False))


def _dtype_name(dtype: torch.dtype) -> str:
    if dtype == torch.float16:
        return "float16"
    if dtype == torch.bfloat16:
        return "bfloat16"
    raise TypeError("Trellis only supports fp16 and bf16 activations")


def query_from_weight(
    weight: PreparedTrellis256DenseWeight,
    *,
    max_rows: int,
    input_dtype: torch.dtype,
    output_mode: str = "functional",
    c_tmp_mode: str = "internal",
    hadamard_128=None,
    gemm_output_provided: bool = False,
    input_f16_provided: bool = False,
    rotated_f16_provided: bool = False,
    rotated_compute_provided: bool = False,
    gemm_output_f16_provided: bool = False,
    output_f16_provided: bool = False,
) -> TrellisQuery:
    """Describe every fixed dense-Trellis execution semantic before preparation."""
    if not isinstance(weight, PreparedTrellis256DenseWeight):
        raise TypeError("Trellis declarations require PreparedTrellis256DenseWeight")
    pair_kind = weight.trellis_pair_kind
    rate_axis = weight.trellis_rate_axis
    layout = "native" if pair_kind is None else f"{str(pair_kind).lower()}_{rate_axis}"
    dtype = _dtype_name(input_dtype)
    in_tree_transform = _is_in_tree_hadamard_128(_supplied_hadamard_128(hadamard_128))
    return TrellisQuery(
        max_rows=int(max_rows),
        in_features=int(weight.in_features),
        out_features=int(weight.out_features),
        input_dtype=dtype,
        compute_dtype=_dtype_name(weight.params_dtype),
        output_dtype=dtype,
        codebook=str(weight.trellis_codebook),
        bits=normalize_trellis_bits(weight.trellis_bits),
        weight_layout=layout,
        pair_kind=pair_kind,
        rate_axis=rate_axis,
        output_mode=output_mode,
        c_tmp_mode=c_tmp_mode,
        transform_mode="supplied" if hadamard_128 is not None else "extension",
        in_tree_transform=in_tree_transform,
        gemm_output_provided=gemm_output_provided,
        input_f16_provided=input_f16_provided,
        rotated_f16_provided=rotated_f16_provided,
        rotated_compute_provided=rotated_compute_provided,
        gemm_output_f16_provided=gemm_output_f16_provided,
        output_f16_provided=output_f16_provided,
    )


@program_cache(scope="preparation")
def _compile_trellis(query_payload, config_payload, ordinal, sm_count):
    """Resolve exactly the native dense GEMM program selected by the session."""
    from b12x.moe._shared.kernels.w4a16.kernel.gemm_launch import compile_w4a16_gemm

    query = TrellisQuery(**dict(query_payload))
    config = TrellisConfig.from_config(FrozenMapping(config_payload))
    element_dtype = "fp16" if query.compute_dtype == "float16" else "bf16"
    gemm_output_dtype = (
        "bf16"
        if (query.transform_mode == "extension" and query.output_dtype == "bfloat16")
        else element_dtype
    )
    route_blocks = (query.max_rows + config.block_rows - 1) // config.block_rows
    with torch.cuda.device(ordinal):
        programs = {
            "gemm": compile_w4a16_gemm(
                size_m=query.max_rows,
                size_n=query.out_features,
                size_k=query.in_features,
                num_experts=1,
                top_k=1,
                mul_topk_weights=False,
                tile_n=config.tile_n,
                tile_k=config.tile_k,
                moe_block_size=config.block_rows,
                max_m_blocks=route_blocks,
                element_dtype=element_dtype,
                output_dtype=gemm_output_dtype,
                weight_layout="trellis_t256",
                scale_format="e4m3_k32",
                w13_layout="packed",
                trellis_bits=query.bits,
                trellis_codebook=query.codebook,
                trellis_pair_kind=query.pair_kind,
                trellis_rate_axis=query.rate_axis,
                dense_route_fast_path=True,
            )
        }
        if query.transform_mode == "extension" or query.in_tree_transform:
            from b12x.moe._shared.kernels.w4a16.kernel.hadamard128 import (
                compile_w4a16_hadamard128,
            )

            programs["had128_pre"] = compile_w4a16_hadamard128(
                has_pre_scale=True,
                has_post_scale=False,
                input_dtype="bf16" if query.input_dtype == "bfloat16" else "fp16",
                output_dtype="fp16",
            )
            programs["had128_post"] = compile_w4a16_hadamard128(
                has_pre_scale=False,
                has_post_scale=True,
                input_dtype=gemm_output_dtype,
                output_dtype="bf16" if query.output_dtype == "bfloat16" else "fp16",
            )
        return programs


def _c_tmp_elements(query: TrellisQuery, config: TrellisConfig, sm_count: int) -> int:
    from b12x.moe._shared.kernels.w4a16.host import packed_gemm_scratch_elements

    route_slots = (
        (query.max_rows + config.block_rows - 1) // config.block_rows
    ) * config.block_rows
    return packed_gemm_scratch_elements(
        size_n=query.out_features,
        route_slots=route_slots,
        moe_block_size=config.block_rows,
        sms=sm_count,
    )


def _lut_memory(query: TrellisQuery, device) -> PersistentMemory | None:
    from b12x.moe._shared.trellis_codebooks import codebook_requires_lut

    if not codebook_requires_lut(query.codebook):
        return None
    resolved = torch.device("cuda", device.ordinal)
    if query.codebook == "lut_e4m3":
        from b12x._lib.quant.lut_e4m3 import lut_e4m3_value_table_resident

        resident = lut_e4m3_value_table_resident(resolved)
        key = ("lut_e4m3_value_table", resolved.type, resolved.index)
        required = 1 << 12
    else:
        from b12x._lib.quant.lut_fp16 import (
            LUT_FP16_SEGMENT_TABLE_BYTES,
            lut_fp16_segment_table_resident,
        )

        resident = lut_fp16_segment_table_resident(resolved)
        key = ("lut_fp16_segment_table", resolved.type, resolved.index)
        required = LUT_FP16_SEGMENT_TABLE_BYTES
    resident_nbytes = (
        resident.numel() * resident.element_size() if resident is not None else 0
    )
    return PersistentMemory(key, required, resident_nbytes)


@dataclass(frozen=True)
class _TrellisExecutionState:
    query: TrellisQuery
    weight: PreparedTrellis256DenseWeight
    device: torch.device
    launch: object
    execution_lut: torch.Tensor | None
    hadamard_128: object
    grid_cap: int
    c_tmp_owner: tuple[object, ...] | None
    plan_handle: int
    # Required c_tmp element count; states built outside materialize() fall back
    # to the size of the launch buffer they were built with.
    c_tmp_elements: int | None = None
    extra_dependencies: tuple[object, ...] = ()

    def __post_init__(self) -> None:
        if self.c_tmp_elements is None and self.launch.c_tmp is not None:
            object.__setattr__(self, "c_tmp_elements", int(self.launch.c_tmp.numel()))
        if self.query.c_tmp_mode == "call" and (
            self.c_tmp_elements is None or int(self.c_tmp_elements) <= 0
        ):
            raise ValueError(
                "Trellis execution state with c_tmp_mode='call' requires a positive "
                "c_tmp_elements count"
            )

    @property
    def __b12x_dependencies__(self):
        return (self.launch.kernel, *self.extra_dependencies)

    def run(
        self,
        x,
        *,
        output=None,
        gemm_output=None,
        input_f16=None,
        rotated_f16=None,
        rotated_compute=None,
        gemm_output_f16=None,
        output_f16=None,
        plan_handle=None,
        c_tmp=None,
        weight=None,
    ):
        from b12x.moe._shared.kernels.w4a16.kernel.execution import run_trellis256_dense
        from b12x.moe._shared.kernels.w4a16.kernel.types import _W4A16GemmLaunch

        if plan_handle is None:
            plan_handle = self.plan_handle
        if not isinstance(x, torch.Tensor) or x.device != self.device:
            raise ValueError("Trellis source device differs from prepared plan")
        if _dtype_name(x.dtype) != self.query.input_dtype:
            raise ValueError("Trellis source dtype differs from preparation")
        if (
            x.ndim != 2
            or int(x.shape[0]) != self.query.max_rows
            or int(x.shape[1]) != self.query.in_features
        ):
            raise ValueError("Trellis plan requires its exact planned [M, K] input")
        if (output is None) != (self.query.output_mode == "functional"):
            raise ValueError("Trellis output mode differs from preparation")
        if self.query.c_tmp_mode == "call":
            if (
                c_tmp is None
                or not isinstance(c_tmp, torch.Tensor)
                or c_tmp.device != self.device
                or c_tmp.dtype != torch.float32
                or not c_tmp.is_contiguous()
                or self.c_tmp_elements is None
                or c_tmp.numel() < self.c_tmp_elements
            ):
                raise ValueError(
                    "call-time Trellis c_tmp must be contiguous 16-byte-aligned float32 "
                    f"on {self.device} with at least {self.c_tmp_elements} elements"
                )
            if not torch.compiler.is_compiling():
                c_tmp_ptr = safe_data_ptr(c_tmp)
                if c_tmp_ptr is not None and c_tmp_ptr % 16:
                    raise ValueError(
                        "call-time Trellis c_tmp must be contiguous 16-byte-aligned "
                        f"float32 on {self.device} with at least "
                        f"{self.c_tmp_elements} elements"
                    )
            launch = _W4A16GemmLaunch(kernel=self.launch.kernel, c_tmp=c_tmp)
        else:
            if c_tmp is not None:
                raise ValueError(
                    "Trellis c_tmp is only accepted when c_tmp_mode='call'"
                )
            launch = self.launch
        for name in (
            "gemm_output",
            "input_f16",
            "rotated_f16",
            "rotated_compute",
            "gemm_output_f16",
            "output_f16",
        ):
            if (locals()[name] is not None) != getattr(self.query, f"{name}_provided"):
                raise ValueError(
                    f"Trellis {name} workspace form differs from preparation"
                )
        resolved_weight = (
            self.weight
            if weight is None
            else _validate_weight_matches_query(
                self.query,
                weight,
                expected_device=self.device,
                context="Trellis run",
            )
        )
        if torch.compiler.is_compiling():
            return _emit_dense(
                self,
                x,
                output,
                gemm_output,
                rotated_f16,
                input_f16,
                rotated_compute,
                gemm_output_f16,
                output_f16,
                plan_handle=plan_handle,
                c_tmp=launch.c_tmp,
                weight=resolved_weight,
            )
        return run_trellis256_dense(
            x,
            resolved_weight,
            launch=launch,
            execution_lut=self.execution_lut,
            grid_cap=self.grid_cap,
            output=output,
            gemm_output=gemm_output,
            input_f16=input_f16,
            rotated_f16=rotated_f16,
            rotated_compute=rotated_compute,
            gemm_output_f16=gemm_output_f16,
            output_f16=output_f16,
            hadamard_128=self.hadamard_128,
        )


def _dense_weight_with_runtime_tensors(weight, **tensors):
    rebound = copy.copy(weight)
    for name, value in tensors.items():
        object.__setattr__(rebound, name, value)
    return rebound


def _validate_dense_c_tmp(c_tmp: torch.Tensor, device, required: int | None) -> None:
    """Apply the plan.memory() c_tmp checks at kernel launch time."""
    if not isinstance(c_tmp, torch.Tensor):
        raise ValueError("Trellis c_tmp must be a tensor")
    if c_tmp.device != device:
        raise ValueError(
            f"Trellis c_tmp device {c_tmp.device} differs from x device {device}"
        )
    if c_tmp.dtype != torch.float32:
        raise ValueError(f"Trellis c_tmp dtype {c_tmp.dtype} is not torch.float32")
    if not c_tmp.is_contiguous():
        raise ValueError("Trellis c_tmp is not contiguous")
    if int(c_tmp.data_ptr()) % 16:
        raise ValueError("Trellis c_tmp address is not 16-byte aligned")
    if required is None or int(required) < 0:
        raise ValueError(
            f"Trellis launch requires a non-negative c_tmp_elements count, got {required!r}"
        )
    if c_tmp.numel() < required:
        raise ValueError(
            f"Trellis c_tmp has {c_tmp.numel()} elements, fewer than the "
            f"{required} the selected launch requires"
        )


def _run_dense_op(
    plan_handle: int,
    x: torch.Tensor,
    trellis: torch.Tensor,
    suh: torch.Tensor,
    svh: torch.Tensor,
    scale: torch.Tensor,
    global_scale: torch.Tensor,
    workspace: torch.Tensor,
    c_tmp: torch.Tensor,
    execution_lut: torch.Tensor | None,
    *,
    output: torch.Tensor | None = None,
    gemm_output: torch.Tensor | None = None,
    rotated_f16: torch.Tensor | None = None,
    input_f16: torch.Tensor | None = None,
    rotated_compute: torch.Tensor | None = None,
    gemm_output_f16: torch.Tensor | None = None,
    output_f16: torch.Tensor | None = None,
) -> torch.Tensor:
    state = require_prepared(
        plan_from_handle(plan_handle), "gemm.trellis_linear", x.device
    )
    weight = _dense_weight_with_runtime_tensors(
        state.weight,
        trellis=trellis,
        suh=suh,
        svh=svh,
        scale=scale,
        global_scale=global_scale,
        workspace=workspace,
    )
    from b12x.moe._shared.kernels.w4a16.kernel import execution
    from b12x.moe._shared.kernels.w4a16.kernel.types import _W4A16GemmLaunch

    _validate_dense_c_tmp(c_tmp, x.device, state.c_tmp_elements)
    launch = _W4A16GemmLaunch(kernel=state.launch.kernel, c_tmp=c_tmp)
    with torch.cuda.device(x.device):
        return execution._run_trellis256_dense_current_device(
            x,
            weight,
            launch=launch,
            execution_lut=execution_lut,
            grid_cap=state.grid_cap,
            output=output,
            gemm_output=gemm_output,
            input_f16=input_f16,
            rotated_f16=rotated_f16,
            rotated_compute=rotated_compute,
            gemm_output_f16=gemm_output_f16,
            output_f16=output_f16,
            hadamard_128=state.hadamard_128,
            stream=None,
        )


_IN_PLACE_OP = "b12x::trellis_dense_run"
_FUNCTIONAL_OP = "b12x::trellis_dense_run_functional"
_SCRATCH_MUTATED = (
    "c_tmp",
    "gemm_output",
    "rotated_f16",
    "input_f16",
    "rotated_compute",
    "gemm_output_f16",
    "output_f16",
)


def _fake_out_features(plan_handle: int, svh: torch.Tensor, op_name: str) -> int:
    plan = validate_fake_plan_handle(
        plan_handle, "gemm.trellis_linear", op_name=op_name
    )
    return plan.query.out_features if plan is not None else svh.shape[0]


def _fake_dense_output(x: torch.Tensor, out_features: int) -> torch.Tensor:
    return torch.empty((x.shape[0], out_features), dtype=x.dtype, device=x.device)


@torch.library.custom_op(
    _IN_PLACE_OP,
    mutates_args=("c_tmp", "output", *_SCRATCH_MUTATED[1:]),
)
def _trellis_dense_run(
    x: torch.Tensor,
    trellis: torch.Tensor,
    suh: torch.Tensor,
    svh: torch.Tensor,
    scale: torch.Tensor,
    global_scale: torch.Tensor,
    workspace: torch.Tensor,
    c_tmp: torch.Tensor,
    output: torch.Tensor,
    execution_lut: torch.Tensor | None,
    plan_handle: int,
    gemm_output: torch.Tensor | None,
    rotated_f16: torch.Tensor | None,
    input_f16: torch.Tensor | None,
    rotated_compute: torch.Tensor | None,
    gemm_output_f16: torch.Tensor | None,
    output_f16: torch.Tensor | None,
) -> None:
    _run_dense_op(
        plan_handle,
        x,
        trellis,
        suh,
        svh,
        scale,
        global_scale,
        workspace,
        c_tmp,
        execution_lut,
        output=output,
        gemm_output=gemm_output,
        rotated_f16=rotated_f16,
        input_f16=input_f16,
        rotated_compute=rotated_compute,
        gemm_output_f16=gemm_output_f16,
        output_f16=output_f16,
    )


@_trellis_dense_run.register_fake
def _trellis_dense_run_fake(
    x: torch.Tensor,
    trellis: torch.Tensor,
    suh: torch.Tensor,
    svh: torch.Tensor,
    scale: torch.Tensor,
    global_scale: torch.Tensor,
    workspace: torch.Tensor,
    c_tmp: torch.Tensor,
    output: torch.Tensor,
    execution_lut: torch.Tensor | None,
    plan_handle: int,
    gemm_output: torch.Tensor | None,
    rotated_f16: torch.Tensor | None,
    input_f16: torch.Tensor | None,
    rotated_compute: torch.Tensor | None,
    gemm_output_f16: torch.Tensor | None,
    output_f16: torch.Tensor | None,
) -> None:
    validate_fake_plan_handle(plan_handle, "gemm.trellis_linear", op_name=_IN_PLACE_OP)
    return None


@torch.library.custom_op(_FUNCTIONAL_OP, mutates_args=_SCRATCH_MUTATED)
def _trellis_dense_run_functional(
    x: torch.Tensor,
    trellis: torch.Tensor,
    suh: torch.Tensor,
    svh: torch.Tensor,
    scale: torch.Tensor,
    global_scale: torch.Tensor,
    workspace: torch.Tensor,
    c_tmp: torch.Tensor,
    execution_lut: torch.Tensor | None,
    plan_handle: int,
    gemm_output: torch.Tensor | None,
    rotated_f16: torch.Tensor | None,
    input_f16: torch.Tensor | None,
    rotated_compute: torch.Tensor | None,
    gemm_output_f16: torch.Tensor | None,
    output_f16: torch.Tensor | None,
) -> torch.Tensor:
    return _run_dense_op(
        plan_handle,
        x,
        trellis,
        suh,
        svh,
        scale,
        global_scale,
        workspace,
        c_tmp,
        execution_lut,
        gemm_output=gemm_output,
        rotated_f16=rotated_f16,
        input_f16=input_f16,
        rotated_compute=rotated_compute,
        gemm_output_f16=gemm_output_f16,
        output_f16=output_f16,
    )


@_trellis_dense_run_functional.register_fake
def _trellis_dense_run_functional_fake(
    x: torch.Tensor,
    trellis: torch.Tensor,
    suh: torch.Tensor,
    svh: torch.Tensor,
    scale: torch.Tensor,
    global_scale: torch.Tensor,
    workspace: torch.Tensor,
    c_tmp: torch.Tensor,
    execution_lut: torch.Tensor | None,
    plan_handle: int,
    gemm_output: torch.Tensor | None,
    rotated_f16: torch.Tensor | None,
    input_f16: torch.Tensor | None,
    rotated_compute: torch.Tensor | None,
    gemm_output_f16: torch.Tensor | None,
    output_f16: torch.Tensor | None,
) -> torch.Tensor:
    return _fake_dense_output(x, _fake_out_features(plan_handle, svh, _FUNCTIONAL_OP))


def _emit_dense(
    state: _TrellisExecutionState,
    x: torch.Tensor,
    output: torch.Tensor | None,
    gemm_output: torch.Tensor | None,
    rotated_f16: torch.Tensor | None,
    input_f16: torch.Tensor | None,
    rotated_compute: torch.Tensor | None,
    gemm_output_f16: torch.Tensor | None,
    output_f16: torch.Tensor | None,
    plan_handle: int,
    c_tmp: torch.Tensor | None = None,
    weight: PreparedTrellis256DenseWeight | None = None,
):
    resolved_weight = state.weight if weight is None else weight
    resolved_c_tmp = state.launch.c_tmp if c_tmp is None else c_tmp
    weight_tensors = (
        resolved_weight.trellis,
        resolved_weight.suh,
        resolved_weight.svh,
        resolved_weight.scale,
        resolved_weight.global_scale,
        resolved_weight.workspace,
    )
    # Optional mutated scratch arguments must be passed positionally: torch's
    # ADInplaceOrView fallback indexes mutated positional args by schema index
    # and raises IndexError when they arrive as kwargs.
    scratch_args = (
        gemm_output,
        rotated_f16,
        input_f16,
        rotated_compute,
        gemm_output_f16,
        output_f16,
    )
    if output is None:
        return _trellis_dense_run_functional(
            x,
            *weight_tensors,
            resolved_c_tmp,
            state.execution_lut,
            plan_handle,
            *scratch_args,
        )
    _trellis_dense_run(
        x,
        *weight_tensors,
        resolved_c_tmp,
        output,
        state.execution_lut,
        plan_handle,
        *scratch_args,
    )
    return output


def _validate_weight_matches_query(
    query: TrellisQuery,
    weight: object,
    *,
    expected_device: torch.device | None = None,
    context: str = "Trellis plan",
) -> PreparedTrellis256DenseWeight:
    if not isinstance(weight, PreparedTrellis256DenseWeight):
        raise TypeError(f"{context} requires PreparedTrellis256DenseWeight")
    if expected_device is not None and weight.trellis.device != expected_device:
        raise ValueError("Trellis weight device differs from prepared plan")
    if (
        query.in_features,
        query.out_features,
        query.compute_dtype,
        query.codebook,
        query.bits,
        query.pair_kind,
        query.rate_axis,
    ) != (
        weight.in_features,
        weight.out_features,
        _dtype_name(weight.params_dtype),
        weight.trellis_codebook,
        weight.trellis_bits,
        weight.trellis_pair_kind,
        weight.trellis_rate_axis,
    ):
        raise ValueError("Trellis declaration metadata differs from prepared weight")
    return weight


def plan(
    query: TrellisQuery,
    *,
    weight: PreparedTrellis256DenseWeight,
    invocation=FrozenMapping(),
    override=None,
    c_tmp=None,
    hadamard_128=None,
) -> Plan:
    """Declare an exact-M Trellis plan; all code is loaded by the session."""
    if not isinstance(query, TrellisQuery):
        raise TypeError("Trellis plan requires TrellisQuery")
    weight = _validate_weight_matches_query(query, weight)
    invocation = FrozenMapping(invocation)
    if invocation:
        raise ValueError("Trellis invocation semantics belong in TrellisQuery")
    supplied = _supplied_hadamard_128(hadamard_128)
    if hadamard_128 is not None and not callable(supplied):
        raise TypeError("hadamard_128 must be callable or expose had_r_128")
    in_tree_transform = _is_in_tree_hadamard_128(supplied)
    if query.transform_mode != (
        "supplied" if hadamard_128 is not None else "extension"
    ):
        raise ValueError(
            "Trellis transform metadata differs from the supplied transform"
        )
    if query.in_tree_transform != in_tree_transform:
        raise ValueError(
            "Trellis in-tree transform metadata differs from the supplied transform"
        )
    if query.c_tmp_mode == "call":
        if c_tmp is not None:
            raise ValueError(
                "Trellis c_tmp must be None at plan() time when c_tmp_mode='call'"
            )
    elif query.c_tmp_mode != ("provided" if c_tmp is not None else "internal"):
        raise ValueError("Trellis c_tmp metadata differs from the supplied workspace")

    def compile_jobs(config, device):
        return (
            CompileJob.create(
                "b12x.gemm.trellis_linear._preparation:_compile_trellis",
                TUNING.encode_query(replace(query, autotune_effort="default")),
                TUNING.encode_config(config),
                CompileJob.DEVICE_ORDINAL,
                device.identity.sm_count,
            ),
        )

    def memory(config, device):
        elements = _c_tmp_elements(query, config, device.identity.sm_count)
        specs = []
        persistent = []
        if query.c_tmp_mode == "call":
            specs.append(
                scratch_buffer_spec(
                    "trellis_linear.c_tmp",
                    nbytes=elements * 4,
                    device=torch.device("cuda", device.ordinal),
                )
            )
        elif c_tmp is not None:
            if (
                c_tmp.device != torch.device("cuda", device.ordinal)
                or c_tmp.dtype != torch.float32
                or not c_tmp.is_contiguous()
                or int(c_tmp.data_ptr()) % 16
                or c_tmp.numel() < elements
            ):
                raise ValueError(
                    "provided Trellis c_tmp cannot cover the selected launch"
                )
            specs.append(
                scratch_buffer_spec(
                    "trellis_linear.c_tmp", nbytes=elements * 4, device=c_tmp.device
                )
            )
        else:
            owner = ("gemm.trellis_linear.c_tmp", current_plan(), device.ordinal)
            resident = _INTERNAL_C_TMPS.get(owner)
            resident_nbytes = (
                resident.numel() * resident.element_size()
                if resident is not None
                else 0
            )
            persistent.append(PersistentMemory(owner, elements * 4, resident_nbytes))
        lut_memory = _lut_memory(query, device)
        if lut_memory is not None:
            persistent.append(lut_memory)
        sizes = {
            "gemm_output": query.max_rows * query.out_features * 2,
            "input_f16": query.max_rows * query.in_features * 2,
            "rotated_f16": query.max_rows * query.in_features * 2,
            "rotated_compute": query.max_rows * query.in_features * 2,
            "gemm_output_f16": query.max_rows * query.out_features * 2,
            "output_f16": query.max_rows * query.out_features * 2,
        }
        for name, nbytes in sizes.items():
            if getattr(query, f"{name}_provided"):
                specs.append(
                    scratch_buffer_spec(
                        f"trellis_linear.{name}",
                        nbytes=nbytes,
                        device=torch.device("cuda", device.ordinal),
                    )
                )
        return MemoryRequirements(tuple(specs), tuple(persistent))

    def materialize(selection, device):
        from b12x.moe._shared.kernels.w4a16.kernel.types import _W4A16GemmLaunch
        from b12x.moe._shared.kernels.w4a16.kernel.execution import (
            _resolve_exl3_hadamard_128,
        )
        from b12x.moe._shared.kernels.w4a16.kernel.config import (
            _trellis256_execution_lut,
        )

        config = selection.config
        programs = _compile_trellis(
            TUNING.encode_query(replace(query, autotune_effort="default")),
            TUNING.encode_config(config),
            device.ordinal,
            device.identity.sm_count,
        )
        load_programs(programs)
        elements = _c_tmp_elements(query, config, device.identity.sm_count)
        resolved_device = torch.device("cuda", device.ordinal)
        c_tmp_owner = None
        if query.c_tmp_mode == "call":
            scratch = None
        elif c_tmp is None:
            c_tmp_owner = (
                "gemm.trellis_linear.c_tmp",
                current_plan(),
                device.ordinal,
            )
            scratch = _INTERNAL_C_TMPS.get(c_tmp_owner)
            if scratch is None or scratch.numel() < elements:
                scratch = torch.empty(
                    elements, dtype=torch.float32, device=resolved_device
                )
                _INTERNAL_C_TMPS[c_tmp_owner] = scratch
        else:
            scratch = c_tmp
        launch = _W4A16GemmLaunch(kernel=programs["gemm"], c_tmp=scratch)
        from b12x.moe._shared.trellis_codebooks import codebook_requires_lut

        lut = (
            None
            if not codebook_requires_lut(query.codebook)
            else _trellis256_execution_lut(resolved_device, query.codebook)
        )
        if query.transform_mode == "extension" or query.in_tree_transform:
            from b12x.moe._shared.kernels.w4a16.kernel.hadamard128 import (
                make_in_tree_hadamard_128,
            )

            pre_launcher = programs["had128_pre"]
            post_launcher = programs["had128_post"]
            resolved_had128 = make_in_tree_hadamard_128(
                pre_launcher=pre_launcher,
                post_launcher=post_launcher,
            )
            extra_deps = (pre_launcher, post_launcher)
        else:
            resolved_had128 = _resolve_exl3_hadamard_128(hadamard_128)
            extra_deps = ()
        return _TrellisExecutionState(
            query=query,
            weight=weight,
            device=resolved_device,
            launch=launch,
            execution_lut=lut,
            hadamard_128=resolved_had128,
            grid_cap=device.identity.sm_count * int(programs["gemm"].blocks_per_sm),
            c_tmp_owner=c_tmp_owner,
            plan_handle=current_plan().handle,
            c_tmp_elements=int(elements),
            extra_dependencies=extra_deps,
        )

    return Plan(
        contract=TUNING,
        query=query,
        invocation=invocation,
        override=override,
        _compile_jobs=compile_jobs,
        _memory_requirements=memory,
        _materialize=materialize,
        _device=weight.trellis.device,
    )
