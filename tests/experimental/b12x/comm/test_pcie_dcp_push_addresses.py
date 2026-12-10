"""Check peer staging arithmetic without importing CUDA or compiling kernels.

The arithmetic coverage includes wider rank counts; GPU synchronization and
native replay require separate multi-GPU tests.
"""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest


_KERNEL = (
    Path(__file__).resolve().parents[4]
    / "flashinfer/experimental/b12x/comm/pcie/_dcp_a2a_cute.py"
)


def _staging_expressions():
    tree = ast.parse(_KERNEL.read_text())
    launch = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "_AllGatherHeadsLaunch"
    )
    push_fn = next(
        node
        for node in launch.body
        if isinstance(node, ast.FunctionDef) and node.name == "_gather_push_generic"
    )
    expressions = [
        node.value
        for node in ast.walk(push_fn)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "staged_pack"
            for target in node.targets
        )
    ]
    assert len(expressions) == 2
    return [compile(ast.Expression(node), str(_KERNEL), "eval") for node in expressions]


@pytest.mark.parametrize("world", (2, 3, 4, 8, 9, 10, 12, 16))
def test_push_staging_addresses_match_rank_order_and_capacity(world):
    write, read = _staging_expressions()
    for batches in (1, 2, 13, 24, 32, 40, 49, 64, 192):
        for local_packs in (4, 8, 24, 32, 33, 72, 1560, 4040):
            for receiver in range(world):
                sources = [rank for rank in range(world) if rank != receiver]
                for slot, source in enumerate(sources):
                    for batch in sorted({0, batches - 1}):
                        for pack in sorted(
                            {
                                0,
                                local_packs - 1,
                                min(31, local_packs - 1),
                                min(32, local_packs - 1),
                            }
                        ):
                            common = dict(
                                Int64=int,
                                batch_index=batch,
                                peers=world - 1,
                                local_packs=local_packs,
                                pack=pack,
                            )
                            written = eval(
                                write,
                                {},
                                dict(
                                    common,
                                    self=SimpleNamespace(_rank=source),
                                    peer=receiver,
                                ),
                            )
                            consumed = eval(
                                read,
                                {},
                                dict(
                                    common,
                                    self=SimpleNamespace(_rank=receiver),
                                    source=source,
                                ),
                            )
                            expected = (batch * (world - 1) + slot) * local_packs + pack
                            assert written == consumed == expected
                            assert 0 <= written < batches * (world - 1) * local_packs
                            # The caller's allocation covers every rank, including self.
                            assert (
                                batches * (world - 1) * local_packs
                                < batches * world * local_packs
                            )
                            if world == 2:
                                assert written == batch * local_packs + pack


def test_dcp_tp3_supported_and_pull_gather_defaults(monkeypatch):
    from b12x.comm.pcie import _dcp_a2a_cute as cute
    from b12x.comm.pcie import _tuning as pcie_tuning
    from b12x.comm.pcie.pcie_dcp_a2a import SUPPORTED_WORLD_SIZES, _staging_layout

    assert 3 in SUPPORTED_WORLD_SIZES
    for surface in (
        "DcpAllToAll.lse_reduce_scatter",
        "DcpAllToAll.all_gather_heads",
        "DcpAllToAllPool.lse_reduce_scatter",
        "DcpAllToAllPool.all_gather_heads",
    ):
        assert 3 in pcie_tuning.SURFACES[surface]

    layout = _staging_layout(
        signal_bytes=4096,
        world_size=3,
        max_batch_size=8,
        total_heads=96,
        head_dim=512,
    )
    assert layout.slot_bytes > 0
    assert layout.staging1_offset == layout.staging0_offset + layout.slot_bytes

    # TP3 enables pull gather by default for asymmetric host-bridge PCIe fabrics;
    # other world sizes default to staggered push.
    assert cute._gather_pull_enabled(3) is True
    assert cute._gather_pull_enabled(2) is False
    assert cute._gather_pull_enabled(4) is False


def test_compile_dcp_surface_context_key_and_capture_pinning(monkeypatch):
    from b12x.comm.pcie import _dcp_a2a_cute as cute
    from b12x.comm.pcie import _dcp_preparation as dcp_prep

    # Explicit gather_pull in PcieQuery.call pins both compile_dcp_surface cache key
    # and is_all_gather_heads_prepared.
    payload_pull = (
        ("surface", "DcpAllToAll.all_gather_heads"),
        ("world_size", 3),
        ("call", (("threads", 256), ("gather_pull", True))),
    )
    payload_push = (
        ("surface", "DcpAllToAll.all_gather_heads"),
        ("world_size", 3),
        ("call", (("threads", 256), ("gather_pull", False))),
    )
    payload_unpinned = (
        ("surface", "DcpAllToAll.all_gather_heads"),
        ("world_size", 3),
        ("call", (("threads", 256),)),
    )

    min_bytes = cute._GATHER_PULL_MIN_BYTES
    assert dcp_prep._compile_dcp_surface_context_key(payload_pull, 0) == (
        True,
        min_bytes,
    )
    assert dcp_prep._compile_dcp_surface_context_key(payload_push, 0) == (
        False,
        0,
    )
    assert dcp_prep._compile_dcp_surface_context_key(payload_unpinned, 0) == (
        True,
        min_bytes,
    )

    # Explicit gather_pull passed to is_all_gather_heads_prepared pins launcher lookup.
    key = cute._gather_launcher_key(3, 0, 256, True, has_gate=False, gather_pull=True)
    monkeypatch.setattr(cute, "_PREPARED_GATHER_LAUNCHERS", {key})
    assert cute.is_all_gather_heads_prepared(3, 0, 256, True, gather_pull=True) is True
    assert (
        cute.is_all_gather_heads_prepared(3, 0, 256, True, gather_pull=False) is False
    )


@pytest.mark.parametrize("world_size", [2, 3, 4, 8])
def test_dcp_preparation_plan_rank_major_out_and_tp3_word_exchange(
    world_size: int,
) -> None:
    from types import SimpleNamespace
    import torch
    from b12x.comm.pcie import _gather_preparation as gather_prep
    from b12x.comm.pcie import _preparation as pcie_prep
    from b12x.comm.pcie._tuning import PcieQuery
    from b12x.preparation import FrozenMapping

    heads_per_rank = 4
    total_heads = heads_per_rank * world_size
    head_dim = 64
    batch = 2
    slot_bytes = 256 * 1024
    base_call = {
        "shape": (batch, heads_per_rank, head_dim),
        "stride": (heads_per_rank * head_dim, head_dim, 1),
        "out_shape": (batch, total_heads, head_dim),
        "out_stride": (total_heads * head_dim, head_dim, 1),
        "dtype": "torch.bfloat16",
        "threads": 256,
        "block_limit": 8,
        "gather_transport": "barrier",
        "disjoint_output": True,
        "pack_aligned": True,
        "word_aligned": True,
        "has_gate": False,
        "rank_major_out": True,
    }
    setup = {
        "max_batch_size": 16,
        "total_heads": total_heads,
        "query_head_dim": head_dim,
        "slot_bytes": slot_bytes,
        "exchange_chunks": 64,
        "exchange_offset": 0,
        "exchange_counter_offset": 2 * slot_bytes,
    }
    runtime = SimpleNamespace(
        rank=0,
        world_size=world_size,
        device=torch.device("cpu"),
        max_batch_size=16,
        total_heads=total_heads,
        query_head_dim=head_dim,
        _slot_bytes=slot_bytes,
        _exchange_chunks=64,
        _exchange_offset=0,
        _exchange_counter_offset=2 * slot_bytes,
        _owned_buffers=(),
    )

    q_rank_major = PcieQuery(
        surface="DcpAllToAll.all_gather_heads",
        world_size=world_size,
        rank=0,
        topology="pcie_ipc",
        call=FrozenMapping(base_call),
        setup=FrozenMapping(setup),
    )
    planned = pcie_prep.plan(q_rank_major, runtime=runtime)
    assert set(planned.query.alternatives.keys()) == {"dcp"}

    # _gather_preparation.validate_query must also reject rank_major_out=True directly.
    q_selected = PcieQuery(
        surface="DcpAllToAll.all_gather_heads",
        world_size=world_size,
        rank=0,
        topology="pcie_ipc",
        call=FrozenMapping(
            {
                **base_call,
                "gather_transport": "selected_ring",
                "submode": "barrier",
                "active_blocks": 8,
            }
        ),
        setup=FrozenMapping(setup),
    )
    with pytest.raises(ValueError, match="rank_major_out"):
        gather_prep.validate_query(q_selected)

    # Without rank_major_out, dcp_word must be offered across TP2/3/4/8 (including TP3).
    q_normal = PcieQuery(
        surface="DcpAllToAll.all_gather_heads",
        world_size=world_size,
        rank=0,
        topology="pcie_ipc",
        call=FrozenMapping({**base_call, "rank_major_out": False}),
        setup=FrozenMapping(setup),
    )
    planned_normal = pcie_prep.plan(q_normal, runtime=runtime)
    assert "dcp_word" in planned_normal.query.alternatives
