"""Host-only geometry revalidation, FakeTensor/meta tracing, and device-scoping tests for PLE hash."""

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
from b12x.sequence import ple_hash
from b12x.sequence.ple_hash import _kernels, _preparation, geometry, reference


_UNBACKED_SOURCES = r".*\._?handle$"


def _caps(
    *, device="cuda:0", max_tokens=16, max_seqs=4, max_order=3, heads_per_order=2
):
    return ple_hash.Caps(
        device=device,
        max_tokens=max_tokens,
        max_seqs=max_seqs,
        vocab_size=1024,
        eos_token_id=2,
        max_order=max_order,
        heads_per_order=heads_per_order,
        base_table_size=64,
        dense_layer_ordinal=0,
    )


def _meta_ple_args(*, tokens=16, seqs=4, max_order=3, head_count=4):
    return (
        torch.empty((tokens,), dtype=torch.int64, device="meta"),
        torch.empty((seqs + 1,), dtype=torch.int32, device="meta"),
        torch.empty((seqs, max_order - 1), dtype=torch.int64, device="meta"),
        torch.empty((1,), dtype=torch.int32, device="meta"),
        torch.empty((1,), dtype=torch.int32, device="meta"),
        torch.empty((max_order,), dtype=torch.int64, device="meta"),
        torch.empty((head_count,), dtype=torch.int64, device="meta"),
        torch.empty((head_count,), dtype=torch.int64, device="meta"),
        torch.empty((tokens, head_count), dtype=torch.int64, device="meta"),
        torch.empty((tokens,), dtype=torch.int32, device="meta"),
    )


def test_geometry_inputs_revalidate_on_repeated_materialize():
    caps = _caps()
    geom = geometry.compute_geometry(caps)
    prime_sizes = torch.tensor(geom.prime_sizes, dtype=torch.int64)
    table_offsets = torch.tensor(geom.table_offsets, dtype=torch.int64)
    multipliers = torch.tensor(geom.multipliers, dtype=torch.int64)
    inputs = geometry._GeometryInputs(
        caps,
        geometry=geom,
        prime_sizes=prime_sizes,
        table_offsets=table_offsets,
        multipliers=multipliers,
    )

    first = inputs.materialize(torch.device("cpu"))
    assert first.geometry == geom

    # Mutating a checkpoint tensor after the first materialize must still be caught.
    multipliers[0] += 2
    with pytest.raises(ValueError, match="disagree with declared PLE geometry"):
        inputs.materialize(torch.device("cpu"))


def test_geometry_helpers_stay_on_cpu_under_meta_default_device():
    caps = _caps()
    with torch.device("meta"):
        sizes, offsets = reference.ple_table_geometry(
            base_size=caps.base_table_size,
            dense_layer_ordinal=caps.dense_layer_ordinal,
            total_heads=caps.head_count,
        )
        mults = reference.ple_multipliers(
            vocab_size=caps.vocab_size,
            max_order=caps.max_order,
            dense_layer_ordinal=caps.dense_layer_ordinal,
        )
        geom = geometry.compute_geometry(caps)
    assert sizes.device.type == "cpu"
    assert offsets.device.type == "cpu"
    assert mults.device.type == "cpu"
    assert geom.prime_sizes == tuple(sizes.tolist())


def test_hash_pipeline_fake_validates_meta_contracts_and_unbacked_symint():
    caps = _caps(max_tokens=16, max_seqs=4, max_order=3, heads_per_order=2)
    plan = ple_hash.plan(caps)
    args = _meta_ple_args(tokens=16, seqs=4, max_order=3, head_count=caps.head_count)
    torch.ops.b12x.ple_hash_pipeline(*args, plan.handle)

    # Wrong output shape vs plan is rejected.
    bad_args = list(args)
    bad_args[8] = torch.empty((8, caps.head_count), dtype=torch.int64, device="meta")
    with pytest.raises(ValueError, match="inconsistent"):
        torch.ops.b12x.ple_hash_pipeline(*bad_args, plan.handle)

    # Mismatched capacity against concrete plan is rejected.
    smaller = _meta_ple_args(tokens=8, seqs=4, max_order=3, head_count=caps.head_count)
    with pytest.raises(ValueError, match="prepared plan geometry"):
        torch.ops.b12x.ple_hash_pipeline(*smaller, plan.handle)

    # Unbacked SymInt handle does not concretize and still checks operand contracts.
    sym_handle = ShapeEnv().create_unbacked_symint()
    with FakeTensorMode():
        _kernels._hash_pipeline_fake(*args, sym_handle)
        wrong_dtype = list(args)
        wrong_dtype[1] = torch.empty((5,), dtype=torch.int64, device="meta")
        with pytest.raises(ValueError, match="query_start_loc"):
            _kernels._hash_pipeline_fake(*wrong_dtype, sym_handle)


def test_hash_pipeline_fake_supports_symbolic_shapes_and_rejects_cpu_plan():
    caps = _caps(max_tokens=16, max_seqs=4, max_order=3, heads_per_order=2)
    plan = ple_hash.plan(caps)
    args = _meta_ple_args(tokens=16, seqs=4, max_order=3, head_count=caps.head_count)
    shape_env = ShapeEnv()
    with FakeTensorMode(shape_env=shape_env) as fake_mode:
        dyn = tuple(
            fake_mode.from_tensor(
                t,
                symbolic_context=StatelessSymbolicContext(
                    dynamic_sizes=[
                        DimDynamic.DYNAMIC
                        if idx in (0, 1, 2, 8, 9) and d == 0
                        else DimDynamic.STATIC
                        for d in range(t.ndim)
                    ]
                ),
            )
            for idx, t in enumerate(args)
        )
        # Hinted symbolic dims matching concrete plan pass.
        _kernels._hash_pipeline_fake(*dyn, plan.handle)
        # Hinted symbolic dims with unbacked handle pass.
        sym_handle = shape_env.create_unbacked_symint()
        _kernels._hash_pipeline_fake(*dyn, sym_handle)
        # Hinted symbolic dim disagreeing with plan geometry is rejected.
        bad_dyn = list(dyn)
        bad_dyn[0] = fake_mode.from_tensor(
            torch.empty((12,), dtype=torch.int64, device="meta"),
            symbolic_context=StatelessSymbolicContext(
                dynamic_sizes=[DimDynamic.DYNAMIC]
            ),
        )
        with pytest.raises(ValueError, match="inconsistent"):
            _kernels._hash_pipeline_fake(*bad_dyn, plan.handle)

    # Plan-independent invalid max_order is rejected under unbacked handle.
    bad_order = _meta_ple_args(tokens=16, seqs=4, max_order=1, head_count=4)
    with pytest.raises(ValueError, match="max_order"):
        _kernels._hash_pipeline_fake(*bad_order, ShapeEnv().create_unbacked_symint())


def test_aot_compile_unbacked_handle_traces_ple_hash_without_concretizing():
    caps = _caps(max_tokens=16, max_seqs=4, max_order=3, heads_per_order=2)
    _ = ple_hash.plan(caps)
    plan = ple_hash.plan(caps)

    class _Holder:
        def __init__(self, p):
            self.handle = p.handle

    holder = _Holder(plan)
    args = _meta_ple_args(tokens=16, seqs=4, max_order=3, head_count=caps.head_count)
    captured: list[str] = []

    def fw_compiler(gm, example_inputs):
        del example_inputs
        captured.append(gm.code)
        return gm

    def fn(*inputs):
        torch.ops.b12x.ple_hash_pipeline(*inputs, holder.handle)
        return inputs[8]

    torch._dynamo.reset()
    with torch.compiler.config.patch(unbacked_sources=_UNBACKED_SOURCES):
        compiled = torch.compile(
            fn, backend=aot_autograd(fw_compiler=fw_compiler), fullgraph=True
        )
        compiled(*args)

    assert captured
    assert "ple_hash_pipeline" in captured[0]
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
        "compile_hash",
        lambda q, cfg, ordinal: (events.append(("compile", ordinal)) or ("p0", "p1")),
    )
    monkeypatch.setattr(
        _preparation,
        "load_programs",
        lambda progs: events.append(("load", progs)),
    )
    monkeypatch.setattr(
        geometry._GeometryInputs,
        "materialize",
        lambda self, device: (events.append(("geom", device)) or "geom_tensors"),
    )

    plan = ple_hash.plan(_caps(device="cuda:3"))
    identity = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
    selection = SimpleNamespace(
        config=_preparation.TUNING.default_config(
            plan.query, DetectedDevice(3, identity)
        )
    )

    with pytest.raises(ValueError, match="cuda:3"):
        plan._materialize(selection, DetectedDevice(0, identity))
    with pytest.raises(ValueError, match="valid CUDA ordinal"):
        plan._materialize(selection, DetectedDevice(None, None))
    with pytest.raises(ValueError, match="valid CUDA ordinal"):
        plan._materialize(selection, DetectedDevice(False, identity))
    cpu_plan = ple_hash.plan(_caps(device="cpu"))
    with pytest.raises(ValueError, match="CUDA plan device"):
        cpu_plan._materialize(selection, DetectedDevice(None, None))
    with pytest.raises(ValueError, match="CUDA plan device"):
        cpu_plan._materialize(selection, DetectedDevice(0, identity))
    assert events == []

    state = plan._materialize(selection, DetectedDevice(3, identity))
    assert state.geometry == "geom_tensors"
    assert events == [
        ("enter", 3),
        ("compile", 3),
        ("load", ("p0", "p1")),
        ("geom", torch.device("cuda:3")),
        ("exit", 3),
    ]
