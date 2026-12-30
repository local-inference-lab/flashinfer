"""Host-only FakeTensor/SymInt, meta dispatch, and device-scoping tests for Mamba-2 SSD."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from torch._dynamo.backends.common import aot_autograd
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import (
    DimDynamic,
    ShapeEnv,
    StatelessSymbolicContext,
)

from b12x.preparation import DetectedDevice, DeviceIdentity
from b12x.sequence.mamba_ssd import _preparation, _tuning
import b12x.sequence.mamba_ssd.api as mamba_api


_UNBACKED_SOURCES = r".*\._?handle$"


def _meta_mamba_args(
    *,
    tokens: int = 32,
    seqs: int = 2,
    slots: int = 4,
    heads: int = 8,
    groups: int = 2,
    head_dim: int = 64,
    dstate: int = 64,
    workspace_bytes: int | None = None,
):
    x = torch.empty((tokens, heads, head_dim), dtype=torch.bfloat16, device="meta")
    dt = torch.empty((tokens, heads), dtype=torch.float32, device="meta")
    A = torch.empty((heads,), dtype=torch.float32, device="meta")
    B = torch.empty((tokens, groups, dstate), dtype=torch.bfloat16, device="meta")
    C = torch.empty((tokens, groups, dstate), dtype=torch.bfloat16, device="meta")
    D = torch.empty((heads,), dtype=torch.float32, device="meta")
    dt_bias = torch.empty((heads,), dtype=torch.float32, device="meta")
    state = torch.empty(
        (slots, heads, head_dim, dstate), dtype=torch.float32, device="meta"
    )
    cu = torch.empty((seqs + 1,), dtype=torch.int32, device="meta")
    src = torch.empty((seqs,), dtype=torch.int32, device="meta")
    dst = torch.empty((seqs,), dtype=torch.int32, device="meta")
    fresh = torch.empty((seqs,), dtype=torch.bool, device="meta")
    num_seqs = torch.empty((1,), dtype=torch.int32, device="meta")
    num_tokens = torch.empty((1,), dtype=torch.int32, device="meta")
    out = torch.empty_like(x)
    workspace = (
        None
        if workspace_bytes is None
        else torch.empty((workspace_bytes,), dtype=torch.uint8, device="meta")
    )
    return (
        x,
        dt,
        A,
        B,
        C,
        D,
        dt_bias,
        state,
        cu,
        src,
        dst,
        fresh,
        num_seqs,
        num_tokens,
        out,
        workspace,
    )


def _query(*, tokens: int = 32, seqs: int = 2, slots: int = 4):
    return _tuning.MambaQuery(
        heads=8,
        groups=2,
        head_dim=64,
        dstate=64,
        max_tokens=tokens,
        max_seqs=seqs,
        max_slots=slots,
        x_stride=8 * 64,
        b_stride=2 * 64,
        c_stride=2 * 64,
        dt_stride=8,
        state_stride=8 * 64 * 64,
        state_dtype="float32",
        dt_dtype="float32",
        d_dtype="float32",
        bias_dtype="float32",
        index_dtype="int32",
    )


def test_run_fake_validates_meta_metadata_and_chunked_workspace():
    short_plan = _preparation.plan(_query(tokens=32), device="cuda:0")
    short_args = _meta_mamba_args(tokens=32, workspace_bytes=None)
    torch.ops.b12x.mamba_ssd_out(*short_args, short_plan.handle)

    req_bytes = _tuning.required_workspace_bytes(8, 2, 64, 64, 256, 2)
    assert req_bytes > 0
    chunked_plan = _preparation.plan(_query(tokens=256), device="cuda:0")
    chunked_args = _meta_mamba_args(tokens=256, workspace_bytes=req_bytes)
    torch.ops.b12x.mamba_ssd_out(*chunked_args, chunked_plan.handle)

    # Missing or undersized workspace is rejected for chunked runs.
    with pytest.raises(ValueError, match="scratch"):
        torch.ops.b12x.mamba_ssd_out(
            *_meta_mamba_args(tokens=256, workspace_bytes=None), chunked_plan.handle
        )
    with pytest.raises(ValueError, match="scratch"):
        torch.ops.b12x.mamba_ssd_out(
            *_meta_mamba_args(tokens=256, workspace_bytes=req_bytes - 4),
            chunked_plan.handle,
        )

    # Capacity mismatch between operands and plan is rejected.
    with pytest.raises(ValueError, match="prepared capacities"):
        torch.ops.b12x.mamba_ssd_out(*short_args, chunked_plan.handle)

    # Mixed meta/CPU devices are rejected.
    bad = list(short_args)
    bad[1] = torch.empty((32, 8), dtype=torch.float32, device="cpu")
    with pytest.raises(ValueError, match="CUDA device"):
        torch.ops.b12x.mamba_ssd_out(*bad, short_plan.handle)

    # Outer-stride mismatch vs plan.query is rejected in _run_fake.
    padded_x = torch.empty((32, 16, 64), dtype=torch.bfloat16, device="meta")[:, :8, :]
    bad_stride = list(short_args)
    bad_stride[0] = padded_x
    with pytest.raises(ValueError, match="strides"):
        torch.ops.b12x.mamba_ssd_out(*bad_stride, short_plan.handle)

    # Zero-stride broadcast dt and state views are rejected even under unbacked handle.
    sym_handle = ShapeEnv().create_unbacked_symint()
    bad_dt = list(short_args)
    bad_dt[1] = torch.empty((1, 8), dtype=torch.float32, device="meta").expand(32, 8)
    with pytest.raises(ValueError, match="outer strides"):
        mamba_api._run_fake(*bad_dt, sym_handle)
    bad_state = list(short_args)
    bad_state[7] = torch.empty(
        (1, 8, 64, 64), dtype=torch.float32, device="meta"
    ).expand(4, 8, 64, 64)
    with pytest.raises(ValueError, match="outer strides"):
        mamba_api._run_fake(*bad_state, sym_handle)

    # Unbacked SymInt handle does not concretize and still validates workspace.
    with FakeTensorMode():
        mamba_api._run_fake(*chunked_args, sym_handle)
        with pytest.raises(ValueError, match="scratch"):
            mamba_api._run_fake(
                *_meta_mamba_args(tokens=256, workspace_bytes=req_bytes - 4),
                sym_handle,
            )

    # Symbolically sized workspace is accepted when its hint satisfies required_bytes
    # and rejected when its hint is too small.
    shape_env = ShapeEnv()
    with FakeTensorMode(shape_env=shape_env) as fake_mode:
        sym_ws_ok = fake_mode.from_tensor(
            torch.empty((req_bytes,), dtype=torch.uint8, device="meta"),
            symbolic_context=StatelessSymbolicContext(
                dynamic_sizes=[DimDynamic.DYNAMIC]
            ),
        )
        mamba_api._run_fake(*chunked_args[:-1], sym_ws_ok, chunked_plan.handle)
        sym_ws_small = fake_mode.from_tensor(
            torch.empty((req_bytes - 4,), dtype=torch.uint8, device="meta"),
            symbolic_context=StatelessSymbolicContext(
                dynamic_sizes=[DimDynamic.DYNAMIC]
            ),
        )
        with pytest.raises(ValueError, match="scratch"):
            mamba_api._run_fake(*chunked_args[:-1], sym_ws_small, chunked_plan.handle)


def test_workspace_formula_matches_chunked_module():
    chunked = pytest.importorskip("b12x.sequence.mamba_ssd._chunked")
    for heads, groups, head_dim, dstate, max_tokens, max_seqs in (
        (8, 2, 64, 64, 128, 1),
        (16, 4, 64, 128, 512, 4),
        (32, 8, 128, 64, 1024, 8),
    ):
        q = SimpleNamespace(
            heads=heads,
            groups=groups,
            head_dim=head_dim,
            dstate=dstate,
            max_tokens=max_tokens,
            max_seqs=max_seqs,
        )
        assert _tuning.chunk_capacity_from_dims(
            max_tokens, max_seqs
        ) == chunked.chunk_capacity(q)
        assert _tuning.workspace_elements_from_dims(
            heads, groups, head_dim, dstate, max_tokens, max_seqs
        ) == chunked.workspace_elements(q)


def test_aot_compile_unbacked_handle_traces_mamba_without_concretizing():
    req_bytes = _tuning.required_workspace_bytes(8, 2, 64, 64, 256, 2)
    # Allocate throwaway plan so handle >= 2 (avoiding ShapeEnv 0/1 specialization).
    _ = _preparation.plan(_query(tokens=256), device="cuda:0")
    plan = _preparation.plan(_query(tokens=256), device="cuda:0")

    class _Holder:
        def __init__(self, p):
            self.handle = p.handle

    holder = _Holder(plan)
    args = _meta_mamba_args(tokens=256, workspace_bytes=req_bytes)
    captured: list[str] = []

    def fw_compiler(gm, example_inputs):
        del example_inputs
        captured.append(gm.code)
        return gm

    def fn(*inputs):
        torch.ops.b12x.mamba_ssd_out(*inputs, holder.handle)
        return inputs[-2]

    torch._dynamo.reset()
    with torch.compiler.config.patch(unbacked_sources=_UNBACKED_SOURCES):
        compiled = torch.compile(
            fn, backend=aot_autograd(fw_compiler=fw_compiler), fullgraph=True
        )
        compiled(*args)

    assert captured
    assert "mamba_ssd_out" in captured[0]
    assert "u0" in captured[0]


def test_preparation_materialize_scopes_cuda_device_and_rejects_mismatch(monkeypatch):
    events: list[tuple[str, object]] = []

    @contextmanager
    def _fake_device(ordinal):
        events.append(("enter", ordinal))
        try:
            yield
        finally:
            events.append(("exit", ordinal))

    monkeypatch.setattr(_preparation.torch.cuda, "device", _fake_device)
    monkeypatch.setattr(
        _preparation,
        "compile_pipeline",
        lambda payload, cfg, ordinal: (events.append(("compile", ordinal)) or "state"),
    )
    monkeypatch.setattr(
        _preparation,
        "load_programs",
        lambda state: events.append(("load", state)),
    )

    q = _query(tokens=32)
    with pytest.raises(ValueError, match="CUDA device"):
        _preparation.plan(q, device="cpu")

    plan = _preparation.plan(q, device="cuda:2")
    unindexed_plan = _preparation.plan(q, device="cuda")
    identity = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
    selection = SimpleNamespace(config=_tuning.MambaConfig(4, 1, 16))

    with pytest.raises(ValueError, match="cuda:2"):
        plan._materialize(selection, DetectedDevice(0, identity))
    with pytest.raises(ValueError, match="valid CUDA ordinal"):
        unindexed_plan._materialize(selection, DetectedDevice(None, None))
    with pytest.raises(ValueError, match="valid CUDA ordinal"):
        unindexed_plan._materialize(selection, DetectedDevice(False, identity))
    assert events == []

    state = plan._materialize(selection, DetectedDevice(2, identity))
    assert state == "state"
    assert events == [
        ("enter", 2),
        ("compile", 2),
        ("load", "state"),
        ("exit", 2),
    ]
