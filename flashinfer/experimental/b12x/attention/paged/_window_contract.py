"""Public window-attention and circular window-staging contracts over paged CuTe kernels."""

from __future__ import annotations

import torch

from b12x._lib.compile_plan import compile_only_launches
from b12x._lib.compiler import (
    KernelCompileSpec,
    compile as compile_kernel,
    run_compiled,
)
from b12x._lib.utils.device import cuda_device_context, current_cuda_stream
from b12x.attention._window_stage import WindowStageKernel

from ._selected_forward import (
    BFloat16,
    Float32,
    Float8E4M3FN,
    Int32,
    Int64,
    _compile,
    _fake_pointer,
    _output_gate_stride,
    _pointer,
    launch_sparse_gqa_merge,
)


def validate_output_gate(output_gate: torch.Tensor | None, query: torch.Tensor) -> int:
    """Validate optional output-gate tensor layout against ``query``."""
    return _output_gate_stride(output_gate, query)


def compile_window_attention(
    *,
    query: torch.Tensor,
    history_key: torch.Tensor,
    history_value: torch.Tensor,
    requests: torch.Tensor,
    output: torch.Tensor,
    rows: int,
    splits: int,
    warps: int,
    first_position: int,
    output_gate: torch.Tensor | None = None,
    device_ordinal: int,
) -> dict[str, object]:
    """Compile circular-window paged GQA attention (and optional split-KV merge) programs."""
    with torch.cuda.device(device_ordinal), compile_only_launches():
        _, raw = _compile(
            query=query,
            key_cache=history_key,
            value_cache=history_value,
            request_ids=requests,
            direct_output=splits == 1,
            selected_forward_fp8=False,
            return_lse=splits != 1,
            kv_warps=warps,
            selection_width=history_key.shape[1],
            first_position=first_position,
            output_gate=output_gate if splits == 1 else None,
        )
        programs: dict[str, object] = {"attention": raw}
        if splits > 1:
            partial = torch.empty(
                (query.shape[0], splits, *query.shape[1:]),
                device="meta",
                dtype=torch.float32,
            )
            lse = torch.empty(partial.shape[:-1], device="meta", dtype=torch.float32)
            programs["merge"] = launch_sparse_gqa_merge(
                partial_output=partial,
                partial_lse=lse,
                output=output,
                output_lse=None,
                rows=rows,
                splits=splits,
                output_gate=output_gate,
            )
        return programs


def run_window_attention(
    programs: dict[str, object],
    *,
    splits: int,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    history_key: torch.Tensor,
    history_value: torch.Tensor,
    requests: torch.Tensor,
    positions: torch.Tensor,
    starts: torch.Tensor,
    begins: torch.Tensor,
    states: torch.Tensor,
    output: torch.Tensor,
    output_gate: torch.Tensor | None,
    descale: torch.Tensor,
    scratch: torch.Tensor,
) -> None:
    """Launch compiled circular-window paged GQA attention (and split-KV merge if split)."""
    rows, heads, dim = query.shape
    partial, lse = _fake_pointer(Float32), _fake_pointer(Float32)
    if splits > 1:
        size = rows * splits * heads * dim
        storage = scratch.view(torch.float32)
        partial = _pointer(storage[:size], Float32)
        lse = _pointer(storage[size:], Float32)
    kv_type = Float8E4M3FN if history_key.dtype == torch.float8_e4m3fn else BFloat16
    continuation = tuple(
        _pointer(tensor, dtype)
        for tensor, dtype in zip(
            (key, value, starts, begins, states),
            (BFloat16, BFloat16, Int64, Int32, Int64),
            strict=True,
        )
    )
    gate_ptr = (
        _pointer(output_gate, BFloat16)
        if output_gate is not None
        else _fake_pointer(BFloat16)
    )
    target_device = query.device
    for name, tensor in (
        ("key", key),
        ("value", value),
        ("history_key", history_key),
        ("history_value", history_value),
        ("requests", requests),
        ("positions", positions),
        ("starts", starts),
        ("begins", begins),
        ("states", states),
        ("output", output),
        ("output_gate", output_gate),
        ("descale", descale),
        ("scratch", scratch),
    ):
        if tensor is not None and tensor.device != target_device:
            raise ValueError(
                f"window attention {name} must be on {target_device}, "
                f"got {tensor.device}"
            )
    with cuda_device_context(target_device):
        stream = current_cuda_stream()
        run_compiled(
            programs["attention"],
            (
                _pointer(query, BFloat16),
                _pointer(history_key, kv_type),
                _pointer(history_value, kv_type),
                _pointer(descale, Float32),
                _pointer(descale, Float32),
                _fake_pointer(Int32),
                _pointer(requests, Int64),
                _fake_pointer(Int32),
                _pointer(positions, Int64),
                partial,
                lse,
                _pointer(output, BFloat16),
                gate_ptr,
                continuation,
                history_key.shape[0],
                starts.numel(),
                0,
                dim**-0.5,
                rows,
                splits,
                stream,
            ),
        )
        if splits > 1:
            run_compiled(
                programs["merge"],
                (
                    partial,
                    lse,
                    _pointer(output, BFloat16),
                    _fake_pointer(Float32),
                    gate_ptr,
                    rows,
                    splits,
                    stream,
                ),
            )


def _window_stage_operands(history_dtype: str):
    import cutlass

    history = (
        cutlass.Float8E4M3FN if history_dtype == "float8_e4m3fn" else cutlass.BFloat16
    )
    return (
        (4, history),
        (4, history),
        (3, cutlass.BFloat16),
        (3, cutlass.BFloat16),
        (4, cutlass.Uint8),
        (4, cutlass.Uint8),
        (1, cutlass.Int64),
        (1, cutlass.Int64),
        (1, cutlass.Int32),
        (1, cutlass.Int32),
        (1, cutlass.Int32),
    )


def compile_window_stage(
    *,
    heads: int,
    dim: int,
    capacity: int,
    window: int,
    history_dtype: str,
    first_position: int,
    device_ordinal: int,
    lookback: int | None = None,
):
    """Compile circular KV window staging kernel into FP8 caller-owned buffers."""
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_fake_tensor

    kernel = WindowStageKernel(
        heads=heads,
        dim=dim,
        capacity=capacity,
        window=window,
        first_position=first_position,
        lookback=lookback,
    )
    operands = tuple(
        make_fake_tensor(
            dtype,
            tuple(cute.sym_int(32) for _ in range(rank)),
            tuple(cute.sym_int(64) for _ in range(rank - 1)) + (1,),
            assumed_align=4,
        )
        for rank, dtype in _window_stage_operands(history_dtype)
    )
    with torch.cuda.device(device_ordinal):
        return compile_kernel(
            kernel,
            *operands,
            cutlass.Int32(1),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "attention.window_stage",
                4,
                (
                    heads,
                    dim,
                    capacity,
                    window,
                    history_dtype,
                    first_position,
                    kernel.lookback,
                ),
            ),
        )


def run_window_stage(
    program,
    arguments: tuple[torch.Tensor, ...],
    *,
    history_dtype: str,
) -> None:
    """Launch a compiled circular KV window staging kernel."""
    import cutlass
    from cutlass.cute.runtime import from_dlpack

    target_device = arguments[0].device
    for idx, tensor in enumerate(arguments[1:], start=1):
        if tensor.device != target_device:
            raise ValueError(
                f"window stage argument[{idx}] must be on {target_device}, "
                f"got {tensor.device}"
            )
    converted = []
    for tensor, (_, dtype) in zip(
        arguments, _window_stage_operands(history_dtype), strict=True
    ):
        storage = (
            tensor.view(torch.uint8) if tensor.dtype == torch.float8_e4m3fn else tensor
        )
        value = from_dlpack(storage, assumed_align=4)
        value.element_type = dtype
        converted.append(value.mark_layout_dynamic(leading_dim=tensor.ndim - 1))
    with cuda_device_context(target_device):
        run_compiled(
            program,
            (*converted, cutlass.Int32(arguments[6].numel()), current_cuda_stream()),
        )
