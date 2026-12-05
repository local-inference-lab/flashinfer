"""P8 specialization of b12x's shared materialized-W4A8 FC2 kernel.

The compute body is the shared ``W4A8MaterializedPhase2Kernel``; the P8 arms
only decode their procedural NPK payload with the table-free decoder in
:mod:`b12x.moe._shared.p8.kernels.npk_decode` instead of the value-table law.
"""

from __future__ import annotations

import cutlass.cute as cute

from b12x.moe._shared.kernels.w4a8_phase2 import (
    W4A8MaterializedPhase2Kernel as _SharedPhase2Kernel,
)
from b12x.moe._shared.p8.kernels.npk_decode import (
    w4a8_trellis_pair_words_rate_dispatch,
)


class P8W4A8MaterializedPhase2Kernel(_SharedPhase2Kernel):
    """The shared phase-2 kernel with the P8 arms' trellis decode law."""

    p8_hidden = 4096
    p8_experts = 288
    trellis_alphabet = "e4m3"

    @cute.jit
    def _trellis_pair_words(self, smem_base, lane, base0, base1, ia, ib, s2, lut_addr):
        return w4a8_trellis_pair_words_rate_dispatch(
            smem_base,
            lane,
            base0,
            base1,
            ia,
            ib,
            s2,
            self.trellis_symbol_bits,
            self.trellis_operands_per_symbol,
            alphabet=self.trellis_alphabet,
        )
