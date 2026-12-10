# Copyright (c) 2026 by the b12x authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CSF inline scale reader configuration for SM120 persistent megakernels.

Provides ``make_csf_readers`` which configures b12x ``CsfInlineReader`` for
both TP=3 (N=768) and TP=4 (N=576), Target (E=384) and Draft (E=128), enabling
``branchless=True`` automatically when supported by ``CsfInlineReader``.
"""

from __future__ import annotations

import inspect
from typing import Tuple

from b12x._lib.quant.csf_inline import CsfInlineReader

CSF_INLINE_SUPPORTS_BRANCHLESS: bool = (
    "branchless" in inspect.signature(CsfInlineReader.__init__).parameters
)


def make_csf_readers(
    num_experts: int,
    intermediate: int,
    hidden: int = 5120,
) -> Tuple[CsfInlineReader, CsfInlineReader]:
    """Build ``CsfInlineReader`` instances for w13 and w2.

    Automatically passes ``branchless=True`` when ``CsfInlineReader`` supports
    branchless predicated exception patching.
    """
    reader_kwargs = {"coherent": False}
    if CSF_INLINE_SUPPORTS_BRANCHLESS:
        reader_kwargs["branchless"] = True
    csf_w13 = CsfInlineReader(
        (
            2 * intermediate,
            hidden // 32,
            1,
            9,
            intermediate,
            hidden // 32,
            num_experts,
            8,
            1,
            3,
            2,
        ),
        **reader_kwargs,
    )
    csf_w2 = CsfInlineReader(
        (
            hidden,
            intermediate // 32,
            1,
            9,
            hidden,
            intermediate // 32,
            num_experts,
            8,
            1,
            3,
            1,
        ),
        **reader_kwargs,
    )
    return csf_w13, csf_w2
