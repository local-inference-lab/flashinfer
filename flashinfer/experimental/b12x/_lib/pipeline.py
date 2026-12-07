"""Unified fenced CuTe-DSL TMA/async pipelines for SM12x b12x kernels.

On SM120/SM121, every MMA instruction is ``mma.sync`` fed by generic-proxy
``LDSM``/``LDS`` shared-memory reads, while TMA writes shared memory through the
async proxy. Upstream ``cutlass.pipeline.PipelineTmaAsync.consumer_release()``
and ``PipelineAsync.consumer_release()`` emit ``mbarrier.arrive`` without a
preceding ``fence.proxy.async.shared::cta`` (``cute.arch.fence_view_async_shared``),
allowing ``ptxas`` to hoist ``SYNCS.ARRIVE`` with ``wait=0x00`` ahead of
in-flight ``LDSM``/``LDS`` scoreboards so the TMA producer can overwrite SMEM
before consumer reads complete.

All b12x TMA and async shared-memory consumer pipelines must use the wrappers in
this module, whose ``consumer_release()`` unconditionally emits
``cute.arch.fence_view_async_shared()`` before ``sync_object_empty.arrive(...)``.
In ``PipelineTmaAsync.consumer_release()``, only ``self.is_signaling_thread``
(lane 0 in single-CTA launches, or lanes ``0..cluster_size-1`` in multicast
clusters) arrives on behalf of the entire consumer warp; it therefore also emits
``cute.arch.sync_warp()`` between ``cute.arch.fence_view_async_shared()`` and
``if_generate(self.is_signaling_thread, ...)`` so every lane's generic-proxy
SMEM loads and async-shared fence complete before the empty mbarrier release.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cutlass.cute as cute
from cutlass import Boolean, Int32, const_expr
from cutlass.cutlass_dsl import dsl_user_op, if_generate
from cutlass.pipeline import (
    Agent,
    CooperativeGroup,
    NamedBarrier,
    PipelineAsync as PipelineAsyncOg,
    PipelineState,
    PipelineTmaAsync as PipelineTmaAsyncOg,
    PipelineTmaStore,
    PipelineUserType,
    make_pipeline_state,
)


class PipelineStateSimple:
    def __init__(self, stages: int, phase_index: Int32):
        self._stages = stages
        self._phase_index = phase_index

    def clone(self, *, loc=None, ip=None) -> "PipelineStateSimple":
        return PipelineStateSimple(self.stages, self._phase_index)

    @property
    def stages(self) -> int:
        return self._stages

    @property
    def index(self) -> Int32:
        return (
            Int32(0)
            if const_expr(self._stages == 1)
            else self._phase_index % self._stages
        )

    @property
    def phase(self) -> Int32:
        return (
            self._phase_index
            if const_expr(self._stages == 1)
            else self._phase_index // self._stages
        )

    def advance(self, *, loc=None, ip=None):
        if const_expr(self._stages == 1):
            self._phase_index ^= 1
        else:
            self._phase_index += 1

    def __extract_mlir_values__(self):
        return [self._phase_index.ir_value()]

    def __new_from_mlir_values__(self, values):
        return PipelineStateSimple(self.stages, Int32(values[0]))


def make_pipeline_state_simple(type: PipelineUserType, stages: int):
    if type is PipelineUserType.Producer:
        return PipelineStateSimple(stages, Int32(stages))
    if type is PipelineUserType.Consumer:
        return PipelineStateSimple(stages, Int32(0))
    assert False, "invalid PipelineUserType"


@dataclass(frozen=True)
class PipelineAsync(PipelineAsyncOg):
    """Fenced ``PipelineAsync`` wrapper for SM12x generic-proxy consumers."""

    @staticmethod
    def create(*args, **kwargs) -> "PipelineAsync":
        obj = PipelineAsyncOg.create(*args, **kwargs)
        object.__setattr__(obj, "__class__", PipelineAsync)
        return obj

    @dsl_user_op
    def consumer_release(
        self,
        state: PipelineState,
        *,
        loc=None,
        ip=None,
    ) -> None:
        cute.arch.fence_view_async_shared(loc=loc, ip=ip)
        self.sync_object_empty.arrive(state.index, self.consumer_mask, loc=loc, ip=ip)


@dataclass(frozen=True)
class PipelineTmaAsync(PipelineTmaAsyncOg, PipelineAsync):
    """Fenced ``PipelineTmaAsync`` wrapper for SM12x TMA producer / generic consumer."""

    @staticmethod
    def create(*args, **kwargs) -> "PipelineTmaAsync":
        obj = PipelineTmaAsyncOg.create(*args, **kwargs)
        object.__setattr__(obj, "__class__", PipelineTmaAsync)
        return obj

    @dsl_user_op
    def producer_acquire(
        self,
        state: PipelineState,
        try_acquire_token: Optional[Boolean] = None,
        extra_tx_count: int = 0,
        *,
        loc=None,
        ip=None,
    ):
        if_generate(
            try_acquire_token is None or try_acquire_token == 0,
            lambda: self.sync_object_empty.wait(
                state.index, state.phase, loc=loc, ip=ip
            ),
            loc=loc,
            ip=ip,
        )
        if const_expr(extra_tx_count == 0):
            self.sync_object_full.arrive(
                state.index, self.producer_mask, loc=loc, ip=ip
            )
        else:
            tx_count = self.sync_object_full.tx_count + extra_tx_count
            self.sync_object_full.arrive_and_expect_tx(
                state.index, tx_count, loc=loc, ip=ip
            )

    @dsl_user_op
    def consumer_release(
        self,
        state: PipelineState,
        *,
        loc=None,
        ip=None,
    ) -> None:
        cute.arch.fence_view_async_shared(loc=loc, ip=ip)
        cute.arch.sync_warp(loc=loc, ip=ip)
        if_generate(
            self.is_signaling_thread,
            lambda: self.sync_object_empty.arrive(
                state.index, self.consumer_mask, loc=loc, ip=ip
            ),
            loc=loc,
            ip=ip,
        )


__all__ = [
    "Agent",
    "CooperativeGroup",
    "NamedBarrier",
    "PipelineAsync",
    "PipelineState",
    "PipelineStateSimple",
    "PipelineTmaAsync",
    "PipelineTmaStore",
    "PipelineUserType",
    "make_pipeline_state",
    "make_pipeline_state_simple",
]
