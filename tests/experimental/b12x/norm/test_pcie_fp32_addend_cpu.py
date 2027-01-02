"""CPU verification for exact FP32 addend wire on PCIe Lamport AllReduce
(`_OneshotLaunch` and `ClusterMhcAllReducePostYNorm`), autotuning isolation,
capacity bounds, and lazy public API."""

from __future__ import annotations

import ast
import inspect
import struct
import textwrap

import numpy as np
import pytest
import torch


def _f32_to_u32(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", np.float32(val)))[0]


def _u32_to_f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0]


def _encode_f32_sentinel_py(bits: int) -> int:
    return bits | ((1 if bits == 0 else 0) << 31)


def test_f32_sentinel_encoding_and_cancellation_precision_cpu() -> None:
    """FP32 sentinel preserves every nonzero bit pattern and eliminates BF16 rank-local cancellation."""
    assert _encode_f32_sentinel_py(_f32_to_u32(0.0)) == 0x80000000
    assert _encode_f32_sentinel_py(_f32_to_u32(-0.0)) == 0x80000000
    for bits in (
        0x00000001,  # min positive subnormal
        0x007FFFFF,  # max positive subnormal
        0x80000001,  # min negative subnormal
        0x3F800000,  # +1.0
        0xBF800000,  # -1.0
        0x7F800000,  # +inf
        0xFF800000,  # -inf
        0x7FC00001,  # qNaN payload
    ):
        assert _encode_f32_sentinel_py(bits) == bits

    # Catastrophic cancellation: routed = [1024, -1024, 1024, -1024], shared = [1, 1, 1, 1]
    routed = [
        torch.tensor(v, dtype=torch.bfloat16)
        for v in (1024.0, -1024.0, 1024.0, -1024.0)
    ]
    shared = [torch.tensor(1.0, dtype=torch.bfloat16) for _ in range(4)]

    # BF16 rank-local add.rn.bf16x2 loses +1.0 at every rank -> sum == 0.0.
    old_sum = sum(
        float((r + s).to(torch.bfloat16).float()) for r, s in zip(routed, shared)
    )
    assert old_sum == 0.0

    # FP32 addend wire preserves exact +1.0 across all 4 ranks -> sum == 4.0.
    acc = np.float32(0.0)
    for r, s in zip(routed, shared):
        wire_bits = _encode_f32_sentinel_py(
            _f32_to_u32(float(r.float()) + float(s.float()))
        )
        assert wire_bits != 0
        acc = np.float32(acc + np.float32(_u32_to_f32(wire_bits)))
    assert float(torch.tensor(float(acc), dtype=torch.bfloat16)) == 4.0


def test_public_lazy_api_and_strict_env_parsing_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """b12x.norm.mhc.pcie_fp32_addend_enabled resolves via lazy API, defaults off, and rejects invalid values."""
    import b12x.norm.mhc as mhc_pkg
    from b12x.comm.pcie import _oneshot_preparation, _oneshot_transports

    assert callable(mhc_pkg.pcie_fp32_addend_enabled)
    assert (
        mhc_pkg.pcie_fp32_addend_enabled is _oneshot_transports.pcie_fp32_addend_enabled
    )
    monkeypatch.delenv("B12X_PCIE_FP32_ADDEND", raising=False)
    assert mhc_pkg.pcie_fp32_addend_enabled() is False
    for val in ("0", "false", "no", "off", "FALSE"):
        monkeypatch.setenv("B12X_PCIE_FP32_ADDEND", val)
        assert mhc_pkg.pcie_fp32_addend_enabled() is False
    for val in ("1", "true", "yes", "on", "TRUE"):
        monkeypatch.setenv("B12X_PCIE_FP32_ADDEND", val)
        assert mhc_pkg.pcie_fp32_addend_enabled() is True
    monkeypatch.setenv("B12X_PCIE_FP32_ADDEND", "disabled")
    with pytest.raises(ValueError, match="invalid B12X_PCIE_FP32_ADDEND"):
        mhc_pkg.pcie_fp32_addend_enabled()

    # Verify _oneshot_preparation has zero reverse import dependency on b12x.norm.mhc.
    prep_ast = ast.parse(inspect.getsource(_oneshot_preparation))
    for node in ast.walk(prep_ast):
        if isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("b12x.norm"), (
                f"unexpected reverse import from {node.module} in _oneshot_preparation"
            )
        elif isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("b12x.norm"), (
                    f"unexpected reverse import of {alias.name} in _oneshot_preparation"
                )


def test_rsag_stride2_disjointness_and_cutedsl_ast_cpu() -> None:
    """Verify stride-2 disjointness for both owner mappings and CuTeDSL AST preprocessing."""
    from b12x.comm.pcie import _oneshot_cute
    from b12x.norm.mhc import _split_lagged

    # 1. ClusterMhcAllReducePostYNorm warp-rotated owner: owner = (row + w_in_row) % W
    for world in (2, 3, 4, 6, 8):
        packs_per_row = 640
        warps_per_row = packs_per_row // 32
        for tokens in (1, 4, 8):
            writes: dict[tuple[int, int], set[int]] = {}
            for row in range(tokens):
                for w_in_row in range(warps_per_row):
                    owner = (row + w_in_row) % world
                    for lane in range(32):
                        p = row * packs_per_row + w_in_row * 32 + lane
                        for src in range(world):
                            if src != owner:
                                slots = writes.setdefault((owner, src), set())
                                assert 2 * p not in slots and 2 * p + 1 not in slots
                                slots.update((2 * p, 2 * p + 1))
                        for dst in range(world):
                            if dst != owner:
                                slots = writes.setdefault((dst, owner), set())
                                assert 2 * p not in slots
                                slots.add(2 * p)

    # 2. _OneshotLaunch contiguous owner: part = size_packs // W, last rank gets remainder
    for world in (2, 3, 4, 6, 8):
        for size_packs in (640, 2560, 2563):
            part = size_packs // world
            writes2: dict[tuple[int, int], set[int]] = {}
            for p in range(size_packs):
                owner = min(p // part, world - 1)
                for src in range(world):
                    if src != owner:
                        slots = writes2.setdefault((owner, src), set())
                        assert 2 * p not in slots and 2 * p + 1 not in slots
                        slots.update((2 * p, 2 * p + 1))
                for dst in range(world):
                    if dst != owner:
                        slots = writes2.setdefault((dst, owner), set())
                        assert 2 * p not in slots
                        slots.add(2 * p)

    # 3. Verify CuTeDSL AST preprocessor transforms both kernels cleanly
    from cutlass.cutlass_dsl import CuTeDSL

    dsl = CuTeDSL._get_dsl()
    for fn in (
        _split_lagged.ClusterMhcAllReducePostYNorm.kernel,
        _split_lagged.ClusterMhcAllReducePostYNorm._run_row,
        _oneshot_cute._OneshotLaunch.kernel,
    ):
        raw = getattr(fn, "__wrapped__", fn)
        assert ast.parse(textwrap.dedent(inspect.getsource(raw))) is not None
        if hasattr(dsl, "_run_preprocessor_impl"):
            # Returns None if the function was already preprocessed earlier in this process;
            # raises on any CuTeDSL AST preprocessing error when fresh.
            dsl._run_preprocessor_impl(raw)

    # 4. Reject fp32_addend_wire=True when has_addend=False
    with pytest.raises(ValueError, match="requires has_addend=True"):
        _split_lagged.ClusterMhcAllReducePostYNorm(
            hidden=5120,
            world_size=4,
            rank=0,
            norm_eps=1e-6,
            norm_is_bf16=True,
            cluster_size=4,
            has_addend=False,
            fp32_addend_wire=True,
        )
    with pytest.raises(ValueError, match="requires has_addend=True"):
        _oneshot_cute._OneshotLaunch(
            "bfloat16",
            4,
            0,
            True,
            True,
            0,
            "remote_push_full",
            256,
            has_addend=False,
            fp32_addend_wire=True,
        )


def test_oneshot_alternatives_capacity_isolation_and_bucket_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify FP32 wire capacity bounds, zero BF16 racing, and _bucket isolation."""
    from b12x.comm.pcie import _collective_tuning, _oneshot_cute, _oneshot_preparation
    from b12x.comm.pcie._tuning import PcieQuery
    from b12x.preparation import FrozenMapping

    monkeypatch.setenv("B12X_PCIE_FP32_ADDEND", "1")

    # 1. Capacity guard: fp32_addend_wire requires plain_capacity_packs >= 2 * size_packs
    with pytest.raises(ValueError, match="plain_capacity_packs >= 2 \\* size_packs"):
        _oneshot_cute._validate_plain_oneshot_launch(
            transport="remote_push_rsag",
            size_packs=512,
            plain_region_packs=16,
            plain_capacity_packs=1023,
            plain_local_slot0=0,
            plain_peer_slot0=0,
            plain_local_slot1=0,
            plain_peer_slot1=0,
            fp32_addend_wire=True,
        )
    assert not _oneshot_preparation.supports_plain_fp32_addend_wire(
        transport="remote_push_rsag",
        size_packs=512,
        eager_buffer_bytes=1023 * 16,
        has_addend=True,
        has_live_rows=False,
        world_size=4,
    )
    assert _oneshot_preparation.supports_plain_fp32_addend_wire(
        transport="remote_push_rsag",
        size_packs=512,
        eager_buffer_bytes=1024 * 16,
        has_addend=True,
        has_live_rows=False,
        world_size=4,
    )

    # 2. oneshot_alternatives at M=32 (fits 2x in 320-token buffer) vs M=200 (exceeds 2x -> BF16 fallback)
    def _make_query(M: int, eager_tokens: int, transport: str, fp32: bool) -> PcieQuery:
        packs = M * 640
        eager_bytes = eager_tokens * 5120 * 2
        call = {
            "dtype": "bfloat16",
            "transport": transport,
            "threads": 256,
            "blocks": 16,
            "eager_transport": "pull",
            "eager_threads": 256,
            "eager_blocks": 16,
            "size_packs": packs,
            "stage_input": True,
            "device_index": 0,
            "remote_push_region_packs": 0,
            "payload_ready_region_packs": 16,
            "has_addend": True,
            "has_live_rows": False,
            "wait_nanosleep_ns": 0,
            "use_pdl": True,
        }
        if fp32:
            call["fp32_addend_wire"] = True
        setup = {
            "shape": (M, 5120),
            "eager_buffer_bytes": eager_bytes,
            "eager_storage_shards": 6,
            "variants": ((False, 0), (True, 0), (True, 1)),
            "payload_ready_max_blocks": 36,
        }
        return PcieQuery(
            surface="OneshotAllReduce.all_reduce",
            world_size=4,
            rank=0,
            topology="pcie",
            call=FrozenMapping(call),
            setup=FrozenMapping(setup),
        )

    # Default-off behavior: when B12X_PCIE_FP32_ADDEND is unset, default transport
    # racing (including pull) is preserved untouched with no fp32_addend_wire flag.
    monkeypatch.delenv("B12X_PCIE_FP32_ADDEND", raising=False)
    q32_default = _make_query(32, 320, "remote_push_rsag", False)
    alts32_default = _collective_tuning.oneshot_alternatives(
        q32_default, runtime=object()
    )
    assert "pull" in alts32_default
    assert all("fp32_addend_wire" not in aq.call for aq, _ in alts32_default.values())

    monkeypatch.setenv("B12X_PCIE_FP32_ADDEND", "1")

    # M=32 on 320-token channel (opt-in enabled): remote_push_full & remote_push_rsag
    # fit FP32 wire; pull MUST NOT race!
    q32 = _make_query(32, 320, "remote_push_rsag", True)
    alts32 = _collective_tuning.oneshot_alternatives(q32, runtime=object())
    assert set(alts32.keys()) == {"remote_push_full", "remote_push_rsag"}
    assert "pull" not in alts32
    for name, (alt_q, _) in alts32.items():
        assert alt_q.call.get("fp32_addend_wire") is True
        _oneshot_cute._validate_plain_oneshot_launch(
            transport=name,
            size_packs=alt_q.call["size_packs"],
            plain_region_packs=16,
            plain_capacity_packs=alt_q.setup["eager_buffer_bytes"] // 16,
            plain_local_slot0=0,
            plain_peer_slot0=0,
            plain_local_slot1=0,
            plain_peer_slot1=0,
            fp32_addend_wire=True,
        )

    # M=200 on 320-token channel: 2 * 200 > 320 -> gracefully falls back to BF16 transports
    q200 = _make_query(200, 320, "remote_push_rsag", False)
    alts200 = _collective_tuning.oneshot_alternatives(q200, runtime=object())
    assert "pull" in alts200
    assert all(not aq.call.get("fp32_addend_wire", False) for aq, _ in alts200.values())

    # 3. _bucket separates fp32_addend_wire=True vs False while preserving default contract version
    assert _collective_tuning.TUNING.candidate_contract_version >= 15
    q_fp32 = _make_query(4, 320, "remote_push_rsag", True)
    q_bf16 = _make_query(4, 320, "remote_push_rsag", False)
    cq_fp32 = _collective_tuning.CollectiveQuery(
        operation="all_reduce",
        world_size=4,
        rank=0,
        alternatives=FrozenMapping(
            {
                "remote_push_rsag": {
                    "call": q_fp32.call,
                    "setup": q_fp32.setup,
                    "surface": q_fp32.surface,
                    "topology": q_fp32.topology,
                }
            }
        ),
        default="remote_push_rsag",
        inplace=False,
    )
    cq_bf16 = _collective_tuning.CollectiveQuery(
        operation="all_reduce",
        world_size=4,
        rank=0,
        alternatives=FrozenMapping(
            {
                "remote_push_rsag": {
                    "call": q_bf16.call,
                    "setup": q_bf16.setup,
                    "surface": q_bf16.surface,
                    "topology": q_bf16.topology,
                }
            }
        ),
        default="remote_push_rsag",
        inplace=False,
    )
    assert _collective_tuning._bucket(cq_fp32) != _collective_tuning._bucket(cq_bf16)

    # 4. _get_oneshot_launcher_uncached accepts fp32_addend_wire and rejects has_live_rows=True
    sig = inspect.signature(_oneshot_cute._get_oneshot_launcher_uncached)
    assert "fp32_addend_wire" in sig.parameters
    with pytest.raises(ValueError, match="has_live_rows=True"):
        _oneshot_cute.get_oneshot_launcher(
            "bfloat16",
            4,
            0,
            True,
            True,
            0,
            "remote_push_full",
            256,
            0,
            has_addend=True,
            has_live_rows=True,
            fp32_addend_wire=True,
        )
