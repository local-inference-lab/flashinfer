"""Host-only contract, FakeTensor/SymInt tracing, and device-scoping tests for MLA compression."""

from __future__ import annotations

from contextlib import contextmanager
import sys
from types import SimpleNamespace

import pytest
import torch
from torch._dynamo.backends.common import aot_autograd
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv, StatelessSymbolicContext

from b12x.attention import mla_compress as op
from b12x.attention.mla_compress import _impl, _preparation
from b12x.preparation import DetectedDevice, DeviceIdentity


_UNBACKED_SOURCES = r".*\._?handle$"


def _meta_tensors(*, ratio: int, tokens: int = 8, requests: int = 2, states: int = 4):
    kwargs = dict(
        values=torch.empty(
            (tokens, 512),
            dtype=torch.float32 if ratio == 2 else torch.bfloat16,
            device="meta",
        ),
        weight=torch.empty((512,), dtype=torch.float32, device="meta"),
        query_start_loc=torch.empty((requests + 1,), dtype=torch.int32, device="meta"),
        positions=torch.empty((requests,), dtype=torch.int64, device="meta"),
        state_ids=torch.empty((requests,), dtype=torch.int64, device="meta"),
        destination_slots=torch.empty((tokens,), dtype=torch.int64, device="meta"),
        live_counts=torch.empty((2,), dtype=torch.int32, device="meta"),
        out=torch.empty((tokens, 512), dtype=torch.bfloat16, device="meta"),
        emitted=torch.empty((tokens,), dtype=torch.bool, device="meta"),
        emitted_slots=torch.empty((tokens,), dtype=torch.int64, device="meta"),
    )
    if ratio == 2:
        kwargs.update(
            gates=torch.empty((tokens, 512), dtype=torch.float32, device="meta"),
            pending_values=torch.empty(
                (states, 512), dtype=torch.float32, device="meta"
            ),
            pending_gates=torch.empty(
                (states, 512), dtype=torch.float32, device="meta"
            ),
            pending_position=torch.empty((states,), dtype=torch.int64, device="meta"),
        )
    return kwargs


def test_ratio2_no_commit_schema_omits_pending_mutations():
    full_schema = torch.ops.b12x.mla_compress_ratio2.default._schema
    no_commit_schema = torch.ops.b12x.mla_compress_ratio2_no_commit.default._schema

    full_mutated = {
        arg.name
        for arg in full_schema.arguments
        if arg.alias_info is not None and arg.alias_info.is_write
    }
    no_commit_mutated = {
        arg.name
        for arg in no_commit_schema.arguments
        if arg.alias_info is not None and arg.alias_info.is_write
    }

    assert full_mutated == {
        "out",
        "emitted",
        "emitted_slots",
        "pending_values",
        "pending_gates",
        "pending_position",
    }
    assert no_commit_mutated == {"out", "emitted", "emitted_slots"}


def test_run_dispatches_skip_commit_to_no_commit_custom_op(monkeypatch):
    assert op.run_ratio2_no_commit is _impl._run_ratio2_no_commit
    calls: list[tuple[str, tuple]] = []

    monkeypatch.setattr(
        _impl,
        "_run_ratio2",
        lambda *args, **kwargs: calls.append(("full", (args, kwargs))),
    )
    monkeypatch.setattr(
        _impl,
        "_run_ratio2_no_commit",
        lambda *args, **kwargs: calls.append(("no_commit", (args, kwargs))),
    )

    plan = op.plan(
        op.Caps(device="cuda:0", max_tokens=8, max_requests=2, max_states=4, ratio=2)
    )
    t = _meta_tensors(ratio=2)
    binding = _impl.Binding(
        _state=SimpleNamespace(),
        values=t["values"],
        gates=t["gates"],
        weight=t["weight"],
        query_start_loc=t["query_start_loc"],
        positions=t["positions"],
        state_ids=t["state_ids"],
        destination_slots=t["destination_slots"],
        live_counts=t["live_counts"],
        pending_values=t["pending_values"],
        pending_gates=t["pending_gates"],
        pending_position=t["pending_position"],
        out=t["out"],
        emitted=t["emitted"],
        emitted_slots=t["emitted_slots"],
        _pointers=(),
        plan=plan,
    )

    _impl.run(binding, skip_commit=False)
    _impl.run(binding, skip_commit=True)

    assert [name for name, _ in calls] == ["full", "no_commit"]

    calls.clear()
    args = (
        plan.handle,
        t["values"],
        t["gates"],
        t["weight"],
        t["query_start_loc"],
        t["positions"],
        t["state_ids"],
        t["destination_slots"],
        t["live_counts"],
        t["pending_values"],
        t["pending_gates"],
        t["pending_position"],
        t["out"],
        t["emitted"],
        t["emitted_slots"],
    )
    op.run_ratio2(*args, skip_commit=False)
    op.run_ratio2(*args, skip_commit=True)
    assert [name for name, _ in calls] == ["full", "no_commit"]


def test_bind_state_no_commit_classifies_pending_as_read_only(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "b12x.attention.mla_compress._cute",
        SimpleNamespace(pointers=lambda tensors: tuple(range(len(tensors)))),
    )
    caps = SimpleNamespace(
        ratio=2,
        max_tokens=2,
        max_requests=1,
        max_states=2,
        device=torch.device("cpu"),
    )
    state = SimpleNamespace(caps=caps)
    shared_pending = torch.zeros((2, 512), dtype=torch.float32)
    base_kwargs = dict(
        values=shared_pending,
        gates=torch.zeros((2, 512), dtype=torch.float32),
        weight=torch.zeros((512,), dtype=torch.float32),
        query_start_loc=torch.zeros((2,), dtype=torch.int32),
        positions=torch.zeros((1,), dtype=torch.int64),
        state_ids=torch.zeros((1,), dtype=torch.int64),
        destination_slots=torch.zeros((2,), dtype=torch.int64),
        live_counts=torch.zeros((2,), dtype=torch.int32),
        pending_values=shared_pending,
        pending_gates=shared_pending,
        pending_position=torch.zeros((2,), dtype=torch.int64),
        out=torch.zeros((2, 512), dtype=torch.bfloat16),
        emitted=torch.zeros((2,), dtype=torch.bool),
        emitted_slots=torch.zeros((2,), dtype=torch.int64),
    )
    # Commit binding rejects pending_* aliasing with each other or with values.
    with pytest.raises(ValueError, match="must not overlap"):
        _impl._bind_state(state, **base_kwargs, mutate_pending=True)

    # No-commit binding treats pending_* as read-only, so read-only sharing passes...
    binding = _impl._bind_state(state, **base_kwargs, mutate_pending=False)
    assert binding.pending_values is shared_pending

    # ...while aliasing a read-only pending tensor with a mutable output still fails.
    backing = torch.zeros((4, 512), dtype=torch.float32)
    alias_out = dict(
        base_kwargs,
        pending_values=backing[:2],
        out=backing[:1].view(torch.bfloat16).reshape(2, 512),
    )
    with pytest.raises(ValueError, match="must not overlap"):
        _impl._bind_state(state, **alias_out, mutate_pending=False)


def test_fake_kernels_validate_meta_contracts_and_accept_unbacked_symint():
    plan_r1 = op.plan(
        op.Caps(device="cuda:0", max_tokens=8, max_requests=2, max_states=4, ratio=1)
    )
    plan_r2 = op.plan(
        op.Caps(device="cuda:0", max_tokens=8, max_requests=2, max_states=4, ratio=2)
    )
    t1 = _meta_tensors(ratio=1)
    t2 = _meta_tensors(ratio=2)

    # Valid meta dispatch passes for all three ops.
    torch.ops.b12x.mla_compress_ratio1(
        plan_r1.handle,
        t1["values"],
        t1["weight"],
        t1["query_start_loc"],
        t1["positions"],
        t1["state_ids"],
        t1["destination_slots"],
        t1["live_counts"],
        t1["out"],
        t1["emitted"],
        t1["emitted_slots"],
    )
    torch.ops.b12x.mla_compress_ratio2(
        plan_r2.handle,
        t2["values"],
        t2["gates"],
        t2["weight"],
        t2["query_start_loc"],
        t2["positions"],
        t2["state_ids"],
        t2["destination_slots"],
        t2["live_counts"],
        t2["pending_values"],
        t2["pending_gates"],
        t2["pending_position"],
        t2["out"],
        t2["emitted"],
        t2["emitted_slots"],
        False,
    )
    torch.ops.b12x.mla_compress_ratio2_no_commit(
        plan_r2.handle,
        t2["values"],
        t2["gates"],
        t2["weight"],
        t2["query_start_loc"],
        t2["positions"],
        t2["state_ids"],
        t2["destination_slots"],
        t2["live_counts"],
        t2["pending_values"],
        t2["pending_gates"],
        t2["pending_position"],
        t2["out"],
        t2["emitted"],
        t2["emitted_slots"],
    )

    # Ratio mismatch between plan and custom op is rejected.
    with pytest.raises(ValueError, match="ratio"):
        torch.ops.b12x.mla_compress_ratio2_no_commit(
            plan_r1.handle,
            t2["values"],
            t2["gates"],
            t2["weight"],
            t2["query_start_loc"],
            t2["positions"],
            t2["state_ids"],
            t2["destination_slots"],
            t2["live_counts"],
            t2["pending_values"],
            t2["pending_gates"],
            t2["pending_position"],
            t2["out"],
            t2["emitted"],
            t2["emitted_slots"],
        )

    # Shape / dtype contract violation is rejected in FakeTensor / meta mode.
    bad_out = torch.empty((4, 512), dtype=torch.bfloat16, device="meta")
    with pytest.raises(ValueError, match="out"):
        torch.ops.b12x.mla_compress_ratio1(
            plan_r1.handle,
            t1["values"],
            t1["weight"],
            t1["query_start_loc"],
            t1["positions"],
            t1["state_ids"],
            t1["destination_slots"],
            t1["live_counts"],
            bad_out,
            t1["emitted"],
            t1["emitted_slots"],
        )

    # Commit-only b12x::mla_compress_ratio2 rejects skip_commit=True.
    with pytest.raises(ValueError, match="commit-only"):
        torch.ops.b12x.mla_compress_ratio2(
            plan_r2.handle,
            t2["values"],
            t2["gates"],
            t2["weight"],
            t2["query_start_loc"],
            t2["positions"],
            t2["state_ids"],
            t2["destination_slots"],
            t2["live_counts"],
            t2["pending_values"],
            t2["pending_gates"],
            t2["pending_position"],
            t2["out"],
            t2["emitted"],
            t2["emitted_slots"],
            True,
        )

    # Unbacked SymInt handle does not concretize and still checks tensor contracts.
    sym_handle = ShapeEnv().create_unbacked_symint()
    with FakeTensorMode():
        _impl._run_ratio2_no_commit_fake(
            sym_handle,
            t2["values"],
            t2["gates"],
            t2["weight"],
            t2["query_start_loc"],
            t2["positions"],
            t2["state_ids"],
            t2["destination_slots"],
            t2["live_counts"],
            t2["pending_values"],
            t2["pending_gates"],
            t2["pending_position"],
            t2["out"],
            t2["emitted"],
            t2["emitted_slots"],
        )
        # 0-D pending_values raises ValueError instead of IndexError.
        with pytest.raises(ValueError, match="pending_values"):
            _impl._run_ratio2_no_commit_fake(
                sym_handle,
                t2["values"],
                t2["gates"],
                t2["weight"],
                t2["query_start_loc"],
                t2["positions"],
                t2["state_ids"],
                t2["destination_slots"],
                t2["live_counts"],
                torch.empty((), dtype=torch.float32, device="meta"),
                t2["pending_gates"],
                t2["pending_position"],
                t2["out"],
                t2["emitted"],
                t2["emitted_slots"],
            )
        with pytest.raises(ValueError, match="gates"):
            _impl._run_ratio2_no_commit_fake(
                sym_handle,
                t2["values"],
                torch.empty((8, 512), dtype=torch.bfloat16, device="meta"),
                t2["weight"],
                t2["query_start_loc"],
                t2["positions"],
                t2["state_ids"],
                t2["destination_slots"],
                t2["live_counts"],
                t2["pending_values"],
                t2["pending_gates"],
                t2["pending_position"],
                t2["out"],
                t2["emitted"],
                t2["emitted_slots"],
            )


def test_fake_kernels_accept_symbolic_dynamic_dimensions_and_reject_mismatches():
    plan_r2 = op.plan(
        op.Caps(device="cuda:0", max_tokens=8, max_requests=2, max_states=4, ratio=2)
    )
    t2 = _meta_tensors(ratio=2, tokens=8, requests=2, states=4)
    shape_env = ShapeEnv()
    with FakeTensorMode(shape_env=shape_env) as fake_mode:
        dyn = {
            k: fake_mode.from_tensor(
                v,
                symbolic_context=StatelessSymbolicContext(
                    dynamic_sizes=[
                        torch.fx.experimental.symbolic_shapes.DimDynamic.DYNAMIC
                        if dim == 0 and k != "live_counts" and k != "weight"
                        else torch.fx.experimental.symbolic_shapes.DimDynamic.STATIC
                        for dim in range(v.ndim)
                    ]
                ),
            )
            for k, v in t2.items()
        }
        # Concrete plan + hinted symbolic dims matching plan capacities pass.
        _impl._run_ratio2_no_commit_fake(
            plan_r2.handle,
            dyn["values"],
            dyn["gates"],
            dyn["weight"],
            dyn["query_start_loc"],
            dyn["positions"],
            dyn["state_ids"],
            dyn["destination_slots"],
            dyn["live_counts"],
            dyn["pending_values"],
            dyn["pending_gates"],
            dyn["pending_position"],
            dyn["out"],
            dyn["emitted"],
            dyn["emitted_slots"],
        )
        # Unbacked handle + distinct hinted symbolic dims (qsl vs positions) pass.
        sym_handle = shape_env.create_unbacked_symint()
        _impl._run_ratio2_no_commit_fake(
            sym_handle,
            dyn["values"],
            dyn["gates"],
            dyn["weight"],
            dyn["query_start_loc"],
            dyn["positions"],
            dyn["state_ids"],
            dyn["destination_slots"],
            dyn["live_counts"],
            dyn["pending_values"],
            dyn["pending_gates"],
            dyn["pending_position"],
            dyn["out"],
            dyn["emitted"],
            dyn["emitted_slots"],
        )
        # Hinted symbolic dim disagreeing with plan capacity is still rejected.
        bad_vals = fake_mode.from_tensor(
            torch.empty((6, 512), dtype=torch.float32, device="meta"),
            symbolic_context=StatelessSymbolicContext(
                dynamic_sizes=[
                    torch.fx.experimental.symbolic_shapes.DimDynamic.DYNAMIC,
                    torch.fx.experimental.symbolic_shapes.DimDynamic.STATIC,
                ]
            ),
        )
        with pytest.raises(ValueError, match="values"):
            _impl._run_ratio2_no_commit_fake(
                plan_r2.handle,
                bad_vals,
                dyn["gates"],
                dyn["weight"],
                dyn["query_start_loc"],
                dyn["positions"],
                dyn["state_ids"],
                dyn["destination_slots"],
                dyn["live_counts"],
                dyn["pending_values"],
                dyn["pending_gates"],
                dyn["pending_position"],
                dyn["out"],
                dyn["emitted"],
                dyn["emitted_slots"],
            )


def test_aot_compile_unbacked_handle_traces_no_commit_without_concretizing():
    # Allocate a throwaway plan so handle >= 2 (avoiding ShapeEnv 0/1 specialization).
    _ = op.plan(
        op.Caps(device="cuda:0", max_tokens=8, max_requests=2, max_states=4, ratio=2)
    )
    plan = op.plan(
        op.Caps(device="cuda:0", max_tokens=8, max_requests=2, max_states=4, ratio=2)
    )

    class _Holder:
        def __init__(self, p):
            self.handle = p.handle

    holder = _Holder(plan)
    t2 = _meta_tensors(ratio=2)
    captured: list[str] = []

    def fw_compiler(gm, example_inputs):
        del example_inputs
        captured.append(gm.code)
        return gm

    def fn(
        values,
        gates,
        weight,
        qsl,
        pos,
        sids,
        dslots,
        lc,
        pv,
        pg,
        pp,
        out,
        emitted,
        eslots,
    ):
        torch.ops.b12x.mla_compress_ratio2_no_commit(
            holder.handle,
            values,
            gates,
            weight,
            qsl,
            pos,
            sids,
            dslots,
            lc,
            pv,
            pg,
            pp,
            out,
            emitted,
            eslots,
        )
        return out

    torch._dynamo.reset()
    with torch.compiler.config.patch(unbacked_sources=_UNBACKED_SOURCES):
        compiled = torch.compile(
            fn, backend=aot_autograd(fw_compiler=fw_compiler), fullgraph=True
        )
        compiled(
            t2["values"],
            t2["gates"],
            t2["weight"],
            t2["query_start_loc"],
            t2["positions"],
            t2["state_ids"],
            t2["destination_slots"],
            t2["live_counts"],
            t2["pending_values"],
            t2["pending_gates"],
            t2["pending_position"],
            t2["out"],
            t2["emitted"],
            t2["emitted_slots"],
        )

    assert captured
    assert "mla_compress_ratio2_no_commit" in captured[0]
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
        "compile_mla_compress",
        lambda payload, ordinal: (events.append(("compile", ordinal)) or "compiled"),
    )
    monkeypatch.setattr(
        _preparation,
        "load_programs",
        lambda compiled: events.append(("load", compiled)),
    )

    plan = op.plan(
        op.Caps(device="cuda:2", max_tokens=8, max_requests=2, max_states=4, ratio=2)
    )
    identity = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
    selection = SimpleNamespace(config=None)

    with pytest.raises(ValueError, match="cuda:2"):
        plan._materialize(selection, DetectedDevice(0, identity))
    with pytest.raises(ValueError, match="valid CUDA ordinal"):
        plan._materialize(selection, DetectedDevice(None, None))
    with pytest.raises(ValueError, match="valid CUDA ordinal"):
        plan._materialize(selection, DetectedDevice(False, identity))
    assert events == []

    state = plan._materialize(selection, DetectedDevice(2, identity))
    assert state.compiled == "compiled"
    assert events == [
        ("enter", 2),
        ("compile", 2),
        ("load", "compiled"),
        ("exit", 2),
    ]
