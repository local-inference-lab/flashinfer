"""CPU unit tests for caller-owned bf16_gemv TC split-K workspace (PR #183)."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from b12x._lib.scratch_layout import SCRATCH_ALIGN_BYTES, align_up
from b12x.gemm.bf16_gemv import _preparation as gemv_prep
from b12x.gemm.bf16_gemv import _tensor_core as tc
from b12x.gemm.bf16_gemv._tuning import GemvConfig, GemvQuery


def test_no_process_global_tc_splitk_pools_or_stream_slots():
    for attr in (
        "_TC_SPLITK_SCRATCH_POOLS",
        "_TC_SPLITK_FLAGS_POOLS",
        "_TC_SPLITK_BUFFERS",
        "_TC_CAPTURE_STREAMS",
        "_TC_EAGER_STREAMS",
        "tc_splitk_buffers",
        "select_tc_splitk_stream_slot",
    ):
        assert not hasattr(tc, attr), (
            f"retired global TC split-K symbol still exists: {attr}"
        )


def test_tc_splitk_workspace_bytes_packs_aligned_partials_and_flags():
    for max_rows, n, split_k in (
        (1, 32, 16),
        (8, 2048, 8),
        (16, 1024, 4),
        (32, 2048, 8),
    ):
        partials = tc.tc_splitk_partials_bytes(max_rows, n, split_k)
        flags = tc.tc_splitk_flags_bytes(n, split_k)
        workspace = tc.tc_splitk_workspace_bytes(max_rows, n, split_k)
        assert partials > 0
        assert flags > 0
        assert workspace == align_up(
            align_up(partials, SCRATCH_ALIGN_BYTES) + flags, SCRATCH_ALIGN_BYTES
        )

    assert tc.tc_splitk_partials_bytes(8, 512, 1) == 0
    assert tc.tc_splitk_flags_bytes(512, 1) == 0
    assert tc.tc_splitk_workspace_bytes(8, 512, 1) == 0


def test_preparation_declares_caller_scratch_not_persistent_memory():
    device_meta = SimpleNamespace(ordinal=0)
    q1 = GemvQuery(
        source_dtype="bfloat16",
        weight_dtype="bfloat16",
        max_rows=1,
        in_features=5120,
        out_features=512,
        source_contiguous=True,
        source_aligned=True,
        weight_contiguous=True,
        weight_aligned=True,
        output_dtype="bfloat16",
        output_contiguous=True,
        output_aligned=True,
        bias_dtype=None,
    )
    q2 = GemvQuery(
        source_dtype="bfloat16",
        weight_dtype="bfloat16",
        max_rows=8,
        in_features=5120,
        out_features=1024,
        source_contiguous=True,
        source_aligned=True,
        weight_contiguous=True,
        weight_aligned=True,
        output_dtype="bfloat16",
        output_contiguous=True,
        output_aligned=True,
        bias_dtype=None,
    )
    cfg = GemvConfig(backend="tc", split_k=8)
    m1 = gemv_prep.plan(q1)._memory_requirements(cfg, device_meta)
    m2 = gemv_prep.plan(q2)._memory_requirements(cfg, device_meta)

    assert m1.persistent == ()
    assert m2.persistent == ()
    assert len(m1.scratch) == 1 and m1.scratch[0].name == "bf16_gemv.tc_splitk"
    assert m1.scratch[0].nbytes == tc.tc_splitk_workspace_bytes(1, 512, 8)
    assert len(m2.scratch) == 1 and m2.scratch[0].name == "bf16_gemv.tc_splitk"
    assert m2.scratch[0].nbytes == tc.tc_splitk_workspace_bytes(8, 1024, 8)


def test_gemv_execution_state_slices_workspace_and_supports_stream_local_fallback(
    monkeypatch,
):
    zeroed = []
    launched = []

    monkeypatch.setattr(
        "b12x._lib.utils.device.zero_u32_async",
        lambda tensor, stream=None: zeroed.append((tensor, stream)),
    )
    monkeypatch.setattr(
        "b12x.gemm.bf16_gemv._kernel._validate",
        lambda x, weight, out, bias: None,
    )

    def fake_launcher(source, weight, out, bias, *, scratch, flags, alpha=None):
        launched.append((scratch, flags))

    query = GemvQuery(
        source_dtype="bfloat16",
        weight_dtype="bfloat16",
        max_rows=8,
        in_features=2048,
        out_features=128,
        source_contiguous=True,
        source_aligned=True,
        weight_contiguous=True,
        weight_aligned=True,
        output_dtype="bfloat16",
        output_contiguous=True,
        output_aligned=True,
        bias_dtype=None,
    )
    state = gemv_prep._GemvExecutionState(
        query=query,
        device=torch.device("cpu"),
        launcher=fake_launcher,
        tc_split_k=4,
        required_workspace=tc.tc_splitk_workspace_bytes(8, 128, 4),
    )

    src = torch.zeros((8, 2048), dtype=torch.bfloat16)
    wt = torch.zeros((128, 2048), dtype=torch.bfloat16)
    out = torch.empty((8, 128), dtype=torch.bfloat16)
    ws = torch.full((state.required_workspace,), 0xFF, dtype=torch.uint8)

    # 1) Caller-provided workspace is forwarded intact with flags=None (launcher slices & zeroes).
    state.run(src, wt, out=out, workspace=ws)
    sc0, fl0 = launched[-1]
    assert sc0 is ws
    assert fl0 is None

    # 2) Omitted workspace allocates a fresh stream-local workspace (no global pool cap).
    state.run(src, wt, out=out, workspace=None)
    sc1, fl1 = launched[-1]
    assert sc1 is not ws
    assert sc1.dtype == torch.uint8
    assert sc1.nbytes == state.required_workspace
    assert fl1 is None
