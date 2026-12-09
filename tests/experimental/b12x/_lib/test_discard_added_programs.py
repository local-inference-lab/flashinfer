"""A failed lazy (first-use) preparation drops only the programs it added."""

from __future__ import annotations

import pytest
import torch

from b12x._lib.compile_plan import ProgramKey
from b12x._lib.program_cache import (
    discard_added_programs,
    program_cache,
    program_cache_snapshot,
    register_program_cache,
)


class _Program:
    """Fake compiled program exposed via ``__b12x_programs__``."""

    def __init__(self, name):
        self.__b12x_programs__ = (ProgramKey("cute", f"fake-{name}", name),)


def test_discard_removes_only_entries_added_after_the_snapshot():
    @program_cache
    def compile_fake(name):
        if name == "boom":
            raise RuntimeError("compiler failed half-way")
        return _Program(name)

    mapping, mirror = {}, {}
    register_program_cache(mapping, mirrors=(mirror,))
    old = compile_fake("old")
    mapping["old"] = old
    snapshot = program_cache_snapshot()

    new = compile_fake("new")
    live = compile_fake("live")
    mapping["new"], mirror["new"] = new, "derived"
    with pytest.raises(RuntimeError):
        compile_fake("boom")
    other = compile_fake("other")
    owned = new.__b12x_programs__ + live.__b12x_programs__

    removed = discard_added_programs(snapshot, owned, keep=live.__b12x_programs__)
    assert removed == 2
    assert compile_fake("old") is old
    assert compile_fake("live") is live
    assert compile_fake("other") is other
    assert compile_fake("new") is not new
    assert mapping == {"old": old} and "new" not in mirror

    later = program_cache(lambda name: _Program(name))
    stale = later("late")
    discard_added_programs(snapshot, stale.__b12x_programs__)
    assert later("late") is not stale


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_failed_first_use_preparation_keeps_earlier_programs_and_graphs():
    """Failed lazy preparation drops only newly compiled programs and keeps live graphs valid."""
    from b12x.gemm import blockscaled
    from b12x.preparation import PreparedCall, prepare_default
    from b12x.testing.reference.helpers import require_b12x

    device = require_b12x()
    generator = torch.Generator(device=device).manual_seed(17)

    def weight(n, k):
        raw = torch.randn(n, k, device=device, generator=generator).to(
            torch.float8_e4m3fn
        )
        scales = torch.full((n, k // 32), 127, device=device, dtype=torch.uint8)
        return blockscaled.pack_mxfp8_linear_weight(raw, scales)

    def plan_for(x, w):
        return blockscaled.plan(
            blockscaled.query_from_call(x, w, activation_mode="a16")
        )

    x_a = torch.randn(8, 512, device=device, generator=generator, dtype=torch.bfloat16)
    w_a = weight(256, 512)
    plan_a = plan_for(x_a, w_a)
    expected_a = blockscaled.mm(x_a, w_a, plan=plan_a)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = blockscaled.mm(x_a, w_a, plan=plan_a)

    x_b = torch.randn(8, 1024, device=device, generator=generator, dtype=torch.bfloat16)
    w_b = weight(384, 1024)
    plan_b = plan_for(x_b, w_b)
    snapshot = program_cache_snapshot()

    def failing_call(state):
        raise RuntimeError("preparation failed after compilation")

    with pytest.raises(RuntimeError, match="after compilation"):
        prepare_default(plan_b.request(name="fails", prepare_call=failing_call))
    after = program_cache_snapshot()
    a_programs = set(plan_a.prepared.programs)
    from b12x._lib.compile_plan import program_keys

    left = set()
    for entries, keys in after.values():
        known = snapshot.get(id(entries))
        before = known[1] if known is not None and known[0] is entries else set()
        for key in keys - before:
            left |= set(program_keys(entries[key])) - a_programs
    assert not left, left

    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(captured, expected_a)
    plan_b = plan_for(x_b, w_b)
    prepare_default(
        plan_b.request(name="ok", prepare_call=lambda s: PreparedCall(run=lambda: None))
    )
    out_b = blockscaled.mm(x_b, w_b, plan=plan_b)
    assert out_b.shape == (8, 384)
    assert torch.isfinite(out_b.float()).all()
