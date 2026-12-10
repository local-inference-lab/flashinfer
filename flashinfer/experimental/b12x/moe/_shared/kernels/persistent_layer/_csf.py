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

"""Branchless predicated CSF inline scale decoding for SM120 persistent megakernels.

Provides:
- ``make_csf_readers``: configures b12x ``CsfInlineReader(branchless=True)`` for
  both TP=3 (N=768) and TP=4 (N=576), Target (E=384) and Draft (E=128).
- ``CsfDirectPlane``: direct 3-stage ring-buffer CSF 1-bit + sparse-exception
  decoder with K-invariant hoisted row bases, zero-exception fast-skip, and
  branchless PTX ``selp.b32`` exception patching (zero SMEM expansion bounce).
"""

from __future__ import annotations

from typing import Tuple

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64, Uint32, Uint64

from b12x._lib.intrinsics.atomics import ld_shared_u32
from b12x._lib.intrinsics.packed import byte_perm
from b12x._lib.quant.csf_blocks import BlockStorageLayout
from b12x._lib.quant.csf_inline import CsfInlineReader

from ._intrinsics import (
    cp_async16_hint_u32,
    cp_async4_hint_u32,
    ld_global_nc_u8_zext_u32_ro,
    ld_global_nc_u16_zext_u32_ro,
    ld_global_nc_u32_ro,
    selp_i32_eq,
    selp_patch_byte_eq,
)


def make_csf_readers(
    num_experts: int,
    intermediate: int,
    hidden: int = 5120,
) -> Tuple[CsfInlineReader, CsfInlineReader]:
    """Build branchless ``CsfInlineReader`` instances for w13 and w2."""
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
        coherent=False,
        branchless=True,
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
        coherent=False,
        branchless=True,
    )
    return csf_w13, csf_w2


class CsfDirectPlane:
    """Compile-time geometry and zero-bounce branchless decoder for 1-bit CSF scales.

    Reads the exact b12x ``CsfBlockPayload`` layout (destination=3, 1-bit codes,
    3-byte split pos/val group records) directly inside warp-specialized ring stages.
    Supports both N=768 (nc always 4, nr always 128) and N=576 (nr tail 64 in w13,
    nc tail 2 in w2 slice 4).
    """

    def __init__(
        self,
        *,
        rows: int,
        columns: int,
        num_experts: int,
        sections: int,
    ):
        self.rows = int(rows)
        self.columns = int(columns)
        self.num_experts = int(num_experts)
        self.sections = int(sections)
        self.layout = BlockStorageLayout(
            self.rows,
            self.columns,
            self.num_experts * self.sections,
            "mxfp4",
            group_record_bytes=True,
        )
        self.column_groups = int(self.layout.column_groups)
        self.groups = int(self.layout.groups)
        self.pages = int(self.layout.pages)
        self.prefixes = int(self.layout.prefixes)
        self.code_bytes = int(self.layout.code_bytes)
        self.off_bases = int(self.layout.bases)
        self.off_codes = int(self.layout.codes)
        self.off_page_bases = int(self.layout.page_bases)
        self.off_offsets = int(self.layout.offsets)
        self.off_recpos = int(self.layout.source_records)
        self.rows_mult_128 = (self.rows % 128) == 0
        self.cols_mult_4 = (self.columns % 4) == 0

    @cute.jit
    def load_value_offset(self, storage_addr: Int64) -> Int64:
        """Load 64-bit byte offset of exception values from payload header."""
        lo = ld_global_nc_u32_ro(storage_addr)
        hi = ld_global_nc_u32_ro(storage_addr + Int64(4))
        return ((hi.to(Uint64) << Uint64(32)) | lo.to(Uint64)).to(Int64)

    @cute.jit
    def load_gdesc(
        self, storage_addr: Int64, source_expert: Int32, source_group: Int32
    ) -> Tuple[Uint32, Uint32]:
        """Compute (first, count) exception range for one 128x4 group inline."""
        page = source_group >> Int32(5)
        pb_idx = source_expert.to(Int64) * Int64(self.pages) + page.to(Int64)
        pb = ld_global_nc_u32_ro(
            storage_addr + Int64(self.off_page_bases) + (pb_idx << Int64(2))
        )
        off_idx = (
            source_expert.to(Int64) * Int64(self.prefixes)
            + source_group.to(Int64)
            + page.to(Int64)
        )
        off_addr = storage_addr + Int64(self.off_offsets) + (off_idx << Int64(1))
        o0 = ld_global_nc_u16_zext_u32_ro(off_addr)
        o1 = ld_global_nc_u16_zext_u32_ro(off_addr + Int64(2))
        return pb + o0, o1 - o0

    @cute.jit
    def load_row_base_u8(
        self, storage_addr: Int64, source_expert: Int32, row: Int32
    ) -> Uint32:
        """Load one K-invariant row base byte."""
        addr = (
            storage_addr
            + Int64(self.off_bases)
            + (source_expert * Int32(self.rows) + row).to(Int64)
        )
        return ld_global_nc_u8_zext_u32_ro(addr)

    @cute.jit
    def stage_codes_1bit(
        self,
        storage_addr: Int64,
        source_expert: Int32,
        row_group: Int32,
        column_group: Int32,
        dst_smem_u32: Int32,
        lane: Int32,
        l2_policy: Uint64,
        *,
        half_idx: Int32 = Int32(-1),
    ) -> None:
        """Async-copy 1-bit codes (32B if half_idx >= 0 else nr*nc/8 <= 64B) to SMEM."""
        if cutlass.const_expr(self.rows_mult_128):
            nr = Int32(128)
        else:
            nr = cutlass.min(Int32(128), Int32(self.rows) - row_group * Int32(128))
        if cutlass.const_expr(self.cols_mult_4):
            nc = Int32(4)
        else:
            nc = cutlass.min(Int32(4), Int32(self.columns) - column_group * Int32(4))
        codes_addr = (
            storage_addr
            + Int64(self.off_codes)
            + source_expert.to(Int64) * Int64(self.code_bytes)
            + row_group.to(Int64) * Int64(128 * self.columns // 8)
            + ((column_group * nr).to(Int64) >> Int64(1))
        )
        if half_idx >= Int32(0):
            # 64-row half (32 bytes = 2 x 16B)
            if lane < Int32(2):
                cp_async16_hint_u32(
                    dst_smem_u32 + (lane << Int32(4)),
                    codes_addr
                    + (half_idx << Int32(5)).to(Int64)
                    + (lane << Int32(4)).to(Int64),
                    l2_policy,
                )
        else:
            nbytes = (nr * nc) >> Int32(3)
            if (nbytes & Int32(15)) == Int32(0):
                if lane < Int32(4) and (lane << Int32(4)) < nbytes:
                    cp_async16_hint_u32(
                        dst_smem_u32 + (lane << Int32(4)),
                        codes_addr + (lane << Int32(4)).to(Int64),
                        l2_policy,
                    )
            else:
                if lane < Int32(16) and (lane << Int32(2)) < nbytes:
                    cp_async4_hint_u32(
                        dst_smem_u32 + (lane << Int32(2)),
                        codes_addr + (lane << Int32(2)).to(Int64),
                        l2_policy,
                    )

    @cute.jit
    def decode_word_single(
        self,
        storage_addr: Int64,
        value_off: Int64,
        codes_smem_u32: Int32,
        local_row: Int32,
        erow_target: Int32,
        base_byte: Uint32,
        first: Uint32,
        cnt: Uint32,
        nc: Int32,
    ) -> Uint32:
        """Decode one lane's packed 4-byte UE8M0 scale word with branchless selp patching."""
        word = Uint32(0)
        if cutlass.const_expr(self.cols_mult_4):
            cword = ld_shared_u32(
                codes_smem_u32 + ((local_row >> Int32(3)) << Int32(2))
            )
            nib = (cword >> ((local_row & Int32(7)) << Int32(2)).to(Uint32)) & Uint32(
                15
            )
            spread = (nib * Uint32(0x00204081)) & Uint32(0x01010101)
            word = base_byte * Uint32(0x01010101) + spread
        else:
            if nc == Int32(4):
                cword = ld_shared_u32(
                    codes_smem_u32 + ((local_row >> Int32(3)) << Int32(2))
                )
                nib = (
                    cword >> ((local_row & Int32(7)) << Int32(2)).to(Uint32)
                ) & Uint32(15)
                spread = (nib * Uint32(0x00204081)) & Uint32(0x01010101)
                word = base_byte * Uint32(0x01010101) + spread
            else:
                cword = ld_shared_u32(
                    codes_smem_u32 + ((local_row >> Int32(4)) << Int32(2))
                )
                c2 = (
                    cword >> ((local_row & Int32(15)) << Int32(1)).to(Uint32)
                ) & Uint32(3)
                spread = (c2 * Uint32(0x00204081)) & Uint32(0x01010101)
                word = base_byte * Uint32(0x00000101) + spread

        # Zero-exception fast-skip: bypassed on ~90%+ of column groups
        if cnt != Uint32(0):
            recpos_base = storage_addr + Int64(self.off_recpos)
            val_base = storage_addr + value_off
            n_exc = cnt.to(Int32)
            for idx in cutlass.range(n_exc, unroll=1):
                entry = first + idx.to(Uint32)
                pos = ld_global_nc_u16_zext_u32_ro(
                    recpos_base + (entry.to(Int64) << Int64(1))
                ).to(Int32)
                if cutlass.const_expr(self.cols_mult_4):
                    erow = pos >> Int32(2)
                    ecol = pos & Int32(3)
                else:
                    erow = selp_i32_eq(nc, Int32(4), pos >> Int32(2), pos >> Int32(1))
                    ecol = selp_i32_eq(nc, Int32(4), pos & Int32(3), pos & Int32(1))
                if erow == erow_target:
                    ev = ld_global_nc_u8_zext_u32_ro(val_base + entry.to(Int64))
                    sh = (ecol << Int32(3)).to(Uint32)
                    word = (word & (~(Uint32(0xFF) << sh))) | (ev << sh)
        return word

    @cute.jit
    def decode_word_pair(
        self,
        storage_addr: Int64,
        value_off: Int64,
        codes_smem_u32: Int32,
        local_r0: Int32,
        local_r1: Int32,
        erow_t0: Int32,
        erow_t1: Int32,
        base0: Uint32,
        base1: Uint32,
        first: Uint32,
        cnt: Uint32,
        nc: Int32,
    ) -> Tuple[Uint32, Uint32]:
        """Decode two row scale words in one pass over sparse exceptions using branchless selp."""
        w0 = Uint32(0)
        w1 = Uint32(0)
        if cutlass.const_expr(self.cols_mult_4):
            cw0 = ld_shared_u32(codes_smem_u32 + ((local_r0 >> Int32(3)) << Int32(2)))
            cw1 = ld_shared_u32(codes_smem_u32 + ((local_r1 >> Int32(3)) << Int32(2)))
            n0 = (cw0 >> ((local_r0 & Int32(7)) << Int32(2)).to(Uint32)) & Uint32(15)
            n1 = (cw1 >> ((local_r1 & Int32(7)) << Int32(2)).to(Uint32)) & Uint32(15)
            w0 = base0 * Uint32(0x01010101) + (
                (n0 * Uint32(0x00204081)) & Uint32(0x01010101)
            )
            w1 = base1 * Uint32(0x01010101) + (
                (n1 * Uint32(0x00204081)) & Uint32(0x01010101)
            )
        else:
            if nc == Int32(4):
                cw0 = ld_shared_u32(
                    codes_smem_u32 + ((local_r0 >> Int32(3)) << Int32(2))
                )
                cw1 = ld_shared_u32(
                    codes_smem_u32 + ((local_r1 >> Int32(3)) << Int32(2))
                )
                n0 = (cw0 >> ((local_r0 & Int32(7)) << Int32(2)).to(Uint32)) & Uint32(
                    15
                )
                n1 = (cw1 >> ((local_r1 & Int32(7)) << Int32(2)).to(Uint32)) & Uint32(
                    15
                )
                w0 = base0 * Uint32(0x01010101) + (
                    (n0 * Uint32(0x00204081)) & Uint32(0x01010101)
                )
                w1 = base1 * Uint32(0x01010101) + (
                    (n1 * Uint32(0x00204081)) & Uint32(0x01010101)
                )
            else:
                cw0 = ld_shared_u32(
                    codes_smem_u32 + ((local_r0 >> Int32(4)) << Int32(2))
                )
                cw1 = ld_shared_u32(
                    codes_smem_u32 + ((local_r1 >> Int32(4)) << Int32(2))
                )
                c0 = (cw0 >> ((local_r0 & Int32(15)) << Int32(1)).to(Uint32)) & Uint32(
                    3
                )
                c1 = (cw1 >> ((local_r1 & Int32(15)) << Int32(1)).to(Uint32)) & Uint32(
                    3
                )
                w0 = base0 * Uint32(0x00000101) + (
                    (c0 * Uint32(0x00204081)) & Uint32(0x01010101)
                )
                w1 = base1 * Uint32(0x00000101) + (
                    (c1 * Uint32(0x00204081)) & Uint32(0x01010101)
                )

        if cnt != Uint32(0):
            recpos_base = storage_addr + Int64(self.off_recpos)
            val_base = storage_addr + value_off
            n_exc = cnt.to(Int32)
            for idx in cutlass.range(n_exc, unroll=1):
                entry = first + idx.to(Uint32)
                pos = ld_global_nc_u16_zext_u32_ro(
                    recpos_base + (entry.to(Int64) << Int64(1))
                ).to(Int32)
                if cutlass.const_expr(self.cols_mult_4):
                    erow = pos >> Int32(2)
                    ecol = pos & Int32(3)
                else:
                    erow = selp_i32_eq(nc, Int32(4), pos >> Int32(2), pos >> Int32(1))
                    ecol = selp_i32_eq(nc, Int32(4), pos & Int32(3), pos & Int32(1))
                if erow == erow_t0 or erow == erow_t1:  # noqa: SIM109
                    ev = ld_global_nc_u8_zext_u32_ro(val_base + entry.to(Int64))
                    sh = (ecol << Int32(3)).to(Uint32)
                    cmask = ~(Uint32(0xFF) << sh)
                    ins = ev << sh
                    w0 = selp_patch_byte_eq(w0, erow, erow_t0, cmask, ins)
                    w1 = selp_patch_byte_eq(w1, erow, erow_t1, cmask, ins)
        return w0, w1
