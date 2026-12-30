"""Static-shape, zero-host-sync GPU physical-key compaction for DCP selected-KV dedup.

Implements a CUDA-graph-safe compaction pipeline that matches
``encode_dcp_physical_keys`` / ``plan_dcp_kv_dedup`` / ``plan_dcp_l20_carry_delta``
without ``torch.unique`` or any D2H synchronization:

1. ``_encode_dcp_keys_kernel`` (Triton): resolves ``(owner, oob_zero, phys_page,
   off_in_page)`` and packs either 31-bit non-negative ``int32`` keys (using a
   2-bit owner / 21-bit page layout for ``world_size <= 4`` up to ``2,097,152``
   pages or a 4-bit owner / 19-bit page layout for ``world_size <= 16`` up to
   ``524,288`` pages, with ``local_page_records <= 128``) or canonical 64-bit
   ``int64`` keys.
2. Either:
   - Sort-based path: ``torch.sort(..., dim=0, stable=False)`` (CUB
     ``DeviceRadixSort``) followed by fused Triton run-head, prefix-sum,
     unique-key scatter, per-rank offset, ``scratch_indices`` invert, and
     optional invalid-tail fill kernels (``_compact_single_cta_kernel`` for
     ``N <= 8,192`` or ``_compact_pass1_counts_kernel`` +
     ``_compact_pass2_scatter_kernel`` for larger ``N``).
   - Sort-free CuTe DSL hash path (``sort_free=True`` on eligible ``u32`` inputs
     in ``_dcp_kv_dedup_hash_cute.py``): deterministic, rank-invariant min-pos
     open-addressed hash compaction that produces owner-contiguous dense
     ``unique_keys``, ``rank_offsets``, and ``scratch_indices`` without radix
     sort.
3. Single-sort L20 carry delta path (``_compact_l20_delta_pass1_kernel`` +
   ``_compact_l20_delta_pass2_kernel``) that sorts once, probes L20's sorted
   base table in L2, and selects carry vs. Slot-0 fallback purely on device.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl

# Canonical signed int64 physical-key bit layout (sign bit 63 is always 0 for valid keys):
#   bits [62:58]: owner       (5 bits -> up to 32 ranks)
#   bit  57:      oob_zero    (1 bit  -> 1 if g >= 0 but page_table/phys_page is OOB)
#   bits [56:10]: phys_page   (47 bits)
#   bits [9:0]:   off_in_page (10 bits -> up to 1,024 records/local page)
DCP_DEDUP_OFF_BITS = 10
DCP_DEDUP_OFF_MASK = (1 << DCP_DEDUP_OFF_BITS) - 1
DCP_DEDUP_PAGE_BITS = 47
DCP_DEDUP_PAGE_MASK = (1 << DCP_DEDUP_PAGE_BITS) - 1
DCP_DEDUP_OOB_BIT = DCP_DEDUP_OFF_BITS + DCP_DEDUP_PAGE_BITS  # 57
DCP_DEDUP_OWNER_SHIFT = DCP_DEDUP_OOB_BIT + 1  # 58
DCP_DEDUP_MAX_WORLD = 1 << (63 - DCP_DEDUP_OWNER_SHIFT)  # 32
DCP_DEDUP_INVALID_KEY = (1 << 63) - 1  # INT64_MAX

# Standard 31-bit signed non-negative int32 key layout (world_size <= 16):
#   bit  31:      0           (non-negative)
#   bits [30:27]: owner       (4 bits -> up to 16 ranks)
#   bit  26:      oob_zero    (1 bit)
#   bits [25:7]:  phys_page   (19 bits -> up to 524,288 pages)
#   bits [6:0]:   off_in_page (7 bits -> up to 128 records/local page)
DCP_DEDUP_U32_OFF_BITS = 7
DCP_DEDUP_U32_PAGE_BITS = 19
DCP_DEDUP_U32_OOB_BIT = DCP_DEDUP_U32_OFF_BITS + DCP_DEDUP_U32_PAGE_BITS  # 26
DCP_DEDUP_U32_OWNER_SHIFT = DCP_DEDUP_U32_OOB_BIT + 1  # 27
DCP_DEDUP_U32_MAX_WORLD = 16
DCP_DEDUP_U32_MAX_PAGES = 1 << DCP_DEDUP_U32_PAGE_BITS  # 524,288
DCP_DEDUP_U32_MAX_OFF = 1 << DCP_DEDUP_U32_OFF_BITS  # 128
DCP_DEDUP_U32_INVALID_KEY = (1 << 31) - 1  # INT32_MAX

# Wide-page 31-bit signed non-negative int32 key layout (world_size <= 4):
#   bit  31:      0           (non-negative)
#   bits [30:29]: owner       (2 bits -> up to 4 ranks)
#   bit  28:      oob_zero    (1 bit; phys_page=0, off=0 -> max OOB key 0x7000_0000)
#   bits [27:7]:  phys_page   (21 bits -> up to 2,097,152 pages; max non-OOB key 0x6FFF_FFFF)
#   bits [6:0]:   off_in_page (7 bits -> up to 128 records/local page)
# Both max OOB (0x7000_0000) and max non-OOB (0x6FFF_FFFF) stay strictly below INT32_MAX.
DCP_DEDUP_U32_WIDE_MAX_WORLD = 4
DCP_DEDUP_U32_WIDE_PAGE_BITS = 21
DCP_DEDUP_U32_WIDE_OOB_BIT = DCP_DEDUP_U32_OFF_BITS + DCP_DEDUP_U32_WIDE_PAGE_BITS  # 28
DCP_DEDUP_U32_WIDE_OWNER_SHIFT = DCP_DEDUP_U32_WIDE_OOB_BIT + 1  # 29
DCP_DEDUP_U32_WIDE_MAX_PAGES = 1 << DCP_DEDUP_U32_WIDE_PAGE_BITS  # 2,097,152

_SINGLE_CTA_MAX_N = 8192
_MULTI_CTA_BLOCK = 1024
_MAX_MULTI_CTA_BLOCKS = 1024
_HASH_CHUNK_SIZE = 512
_MAX_HASH_CHUNKS = 1024
_INT32_MAX = 0x7FFF_FFFF


def _tensor_byte_span(tensor: torch.Tensor) -> tuple[int, int] | None:
    """Return ``[lo, hi)`` byte offsets touched by ``tensor`` inside its untyped storage."""
    if tensor.numel() == 0:
        return None
    elem = int(tensor.element_size())
    base = int(tensor.storage_offset()) * elem
    lo = base
    hi = base + elem
    for size, stride in zip(tensor.shape, tensor.stride()):
        if int(size) <= 1 or int(stride) == 0:
            continue
        delta = (int(size) - 1) * int(stride) * elem
        if delta > 0:
            hi += delta
        else:
            lo += delta
    return lo, hi


def _tensors_overlap_storage(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Return True when ``a`` and ``b`` access overlapping byte ranges on the same device."""
    if a.device != b.device:
        return False
    span_a = _tensor_byte_span(a)
    span_b = _tensor_byte_span(b)
    if span_a is None or span_b is None:
        return False
    stor_a = a.untyped_storage()
    stor_b = b.untyped_storage()
    ptr_a = int(stor_a.data_ptr())
    ptr_b = int(stor_b.data_ptr())
    if ptr_a != 0 and ptr_b != 0:
        a_lo, a_hi = ptr_a + span_a[0], ptr_a + span_a[1]
        b_lo, b_hi = ptr_b + span_b[0], ptr_b + span_b[1]
        return a_lo < b_hi and b_lo < a_hi
    if stor_a._cdata != stor_b._cdata:
        return False
    return span_a[0] < span_b[1] and span_b[0] < span_a[1]


def resolve_u32_key_layout(
    *,
    world_size: int,
    u32_wide_pages: bool | None = None,
) -> tuple[bool, int, int, int, int, int]:
    """Return ``(wide_pages, page_bits, oob_bit, owner_shift, owner_mask, max_world)`` for int32 keys."""
    w = int(world_size)
    if not 1 <= w <= DCP_DEDUP_U32_MAX_WORLD:
        raise ValueError(
            f"int32 physical keys support world_size in [1, {DCP_DEDUP_U32_MAX_WORLD}], got {w}"
        )
    if u32_wide_pages is None:
        wide = w <= DCP_DEDUP_U32_WIDE_MAX_WORLD
    else:
        wide = bool(u32_wide_pages)
        if wide and w > DCP_DEDUP_U32_WIDE_MAX_WORLD:
            raise ValueError(
                f"wide-page int32 physical keys require world_size <= "
                f"{DCP_DEDUP_U32_WIDE_MAX_WORLD}, got {w}"
            )
    if wide:
        return (
            True,
            DCP_DEDUP_U32_WIDE_PAGE_BITS,
            DCP_DEDUP_U32_WIDE_OOB_BIT,
            DCP_DEDUP_U32_WIDE_OWNER_SHIFT,
            0x3,
            DCP_DEDUP_U32_WIDE_MAX_WORLD,
        )
    return (
        False,
        DCP_DEDUP_U32_PAGE_BITS,
        DCP_DEDUP_U32_OOB_BIT,
        DCP_DEDUP_U32_OWNER_SHIFT,
        0xF,
        DCP_DEDUP_U32_MAX_WORLD,
    )


def u32_max_pages_for_world_size(
    world_size: int,
    *,
    u32_wide_pages: bool | None = None,
) -> int:
    """Return the maximum ``num_pages`` supported by 31-bit signed int32 physical keys."""
    _, page_bits, _, _, _, _ = resolve_u32_key_layout(
        world_size=world_size,
        u32_wide_pages=u32_wide_pages,
    )
    return 1 << page_bits


def _validate_scratch_indices_out(
    scratch_indices_out: torch.Tensor | None,
    *,
    rows: int,
    topk: int,
    device: torch.device,
    inputs: tuple[torch.Tensor | None, ...],
) -> torch.Tensor | None:
    """Validate an optional preallocated ``scratch_indices_out`` buffer and reject input aliasing."""
    if scratch_indices_out is None:
        return None
    if (
        tuple(scratch_indices_out.shape) != (int(rows), int(topk))
        or scratch_indices_out.dtype != torch.int32
        or not scratch_indices_out.is_contiguous()
        or scratch_indices_out.device != device
    ):
        raise ValueError(
            f"scratch_indices_out must be contiguous torch.int32 "
            f"({rows}, {topk}) on {device}"
        )
    for inp in inputs:
        if inp is not None and _tensors_overlap_storage(scratch_indices_out, inp):
            raise ValueError("scratch_indices_out must not alias compaction inputs")
    return scratch_indices_out


def _canonicalize_packed_keys(
    keys: torch.Tensor,
    *,
    world_size: int,
    u32_wide_pages: bool | None = False,
) -> torch.Tensor:
    """Map negative keys and out-of-world owner keys to the width-appropriate invalid sentinel.

    Defaults ``u32_wide_pages=False`` (standard 4-bit owner / 19-bit page layout)
    for raw ``int32`` key inputs; pass ``u32_wide_pages=True`` (or ``None`` for
    ``world_size <= 4`` auto-selection) when operating on 21-bit wide-page keys.
    """
    w = int(world_size)
    if keys.dtype == torch.int32:
        _, _, _, owner_shift, _, max_world = resolve_u32_key_layout(
            world_size=w,
            u32_wide_pages=u32_wide_pages,
        )
        invalid = DCP_DEDUP_U32_INVALID_KEY
        if w < max_world:
            valid = (keys >= 0) & (keys < (w << owner_shift))
        else:
            valid = (keys >= 0) & (keys != invalid)
    else:
        invalid = DCP_DEDUP_INVALID_KEY
        if w < DCP_DEDUP_MAX_WORLD:
            valid = (keys >= 0) & (keys < (w << DCP_DEDUP_OWNER_SHIFT))
        else:
            valid = (keys >= 0) & (keys != invalid)
    invalid_fill = torch.full((), invalid, dtype=keys.dtype, device=keys.device)
    return torch.where(valid, keys, invalid_fill).contiguous()


def can_use_u32_physical_key(
    *,
    world_size: int,
    num_pages: int | None,
    local_page_records: int,
    u32_wide_pages: bool | None = None,
) -> bool:
    """Return True when packed physical keys fit in non-negative 31-bit signed int32.

    When ``u32_wide_pages`` is ``None``, selects the 21-bit wide-page layout
    (``2,097,152`` pages) for ``world_size <= 4`` and the 19-bit layout
    (``524,288`` pages) for ``5 <= world_size <= 16``, matching the bundled
    ``compact_dcp_physical_keys_gpu`` and ``compact_dcp_l20_delta_gpu`` entry
    points. Pass ``u32_wide_pages=False`` to query the standard 19-bit layout
    used by default in raw-key APIs (``encode_dcp_physical_keys_gpu`` and
    ``compact_encoded_dcp_keys_gpu``).
    """
    w = int(world_size)
    if num_pages is None or not 1 <= w <= DCP_DEDUP_U32_MAX_WORLD:
        return False
    if u32_wide_pages is True and w > DCP_DEDUP_U32_WIDE_MAX_WORLD:
        return False
    max_pages = u32_max_pages_for_world_size(w, u32_wide_pages=u32_wide_pages)
    return (
        0 <= int(num_pages) <= max_pages
        and 1 <= int(local_page_records) <= DCP_DEDUP_U32_MAX_OFF
    )


@dataclass(frozen=True)
class DCPDedupCompactResult:
    """Static-shape, zero-host-sync physical-key compaction outputs.

    ``unique_keys[:unique_count]`` is partitioned into owner-contiguous slices
    bounded by ``rank_offsets[0 : world_size + 1]``. When ``keys_sorted`` is
    ``True`` (sort-based compactors), ``unique_keys[:unique_count]`` is globally
    sorted in strictly ascending order as required by
    ``compact_dcp_l20_delta_gpu`` binary search. When ``keys_sorted`` is
    ``False`` (sort-free hash compactor), each owner slice is ordered by
    ascending first appearance rather than key value, which satisfies
    ``PCIeDCPKVGather.gather_dedup`` but cannot serve as ``base_unique_keys``
    for ``compact_dcp_l20_delta_gpu``.

    When ``tail_filled`` is ``True``, ``unique_keys[unique_count:max_unique]``
    is filled with ``DCP_DEDUP_INVALID_KEY``; when ``False``, tail slots beyond
    ``unique_count`` are left uninitialized and consumers must bound reads by
    ``unique_count`` and ``rank_offsets``.
    """

    unique_keys: torch.Tensor  # int64 [max_unique], owner-contiguous active prefix
    unique_count: torch.Tensor  # int32 [1], committed unique count (0 on overflow)
    total_unique: (
        torch.Tensor
    )  # int32 [1], true unique valid key count before overflow check
    rank_offsets: (
        torch.Tensor
    )  # int32 [world_size + 1], contiguous per-rank slice bounds
    scratch_indices: torch.Tensor  # int32 [rows, topk], flat slot index or -1
    overflow: torch.Tensor  # bool [1], True iff total_unique > max_unique
    slot_offset: int
    max_unique: int
    world_size: int
    rows: int
    topk: int
    keys_sorted: bool = True
    tail_filled: bool = True


@dataclass(frozen=True)
class DCPL20DeltaCompactResult:
    """Static-shape, single-sort L20 carry delta compaction outputs."""

    active_unique_keys: torch.Tensor  # int64 [slot_capacity], active keys to transfer
    active_rank_offsets: (
        torch.Tensor
    )  # int32 [world_size + 1], active per-rank slice bounds
    active_unique_count: torch.Tensor  # int32 [1], exact unique records to transfer
    active_dst_offset: (
        torch.Tensor
    )  # int32 [1], delta_offset if used_carry else fallback_offset
    scratch_indices: torch.Tensor  # int32 [rows, topk], unified zero-scatter indices
    used_carry: (
        torch.Tensor
    )  # bool [1], True iff carry_valid and total_miss <= delta_cap
    delta_overflow: (
        torch.Tensor
    )  # bool [1], True iff carry_valid and total_miss > delta_cap
    total_all_unique: torch.Tensor  # int32 [1], total intra-layer unique keys
    total_miss_unique: torch.Tensor  # int32 [1], unique keys absent from L20 base


@triton.jit
def _expand_key_to_i64(
    key_i64,
    USE_U32: tl.constexpr,
    U32_WIDE_PAGES: tl.constexpr,
):
    if USE_U32:
        if U32_WIDE_PAGES:
            k_owner = (key_i64 >> 29) & 0x3
            k_oob = (key_i64 >> 28) & 1
            k_phys = (key_i64 >> 7) & 0x1FFFFF
        else:
            k_owner = (key_i64 >> 27) & 0xF
            k_oob = (key_i64 >> 26) & 1
            k_phys = (key_i64 >> 7) & 0x7FFFF
        k_off = key_i64 & 0x7F
        return (k_owner << 58) | (k_oob << 57) | (k_phys << 10) | k_off
    return key_i64


@triton.jit
def _probe_base_keys(
    target_i64,
    probe_mask,
    base_keys_ptr,
    base_count,
    base_cap,
    SEARCH_STEPS: tl.constexpr,
):
    """Vectorized lower-bound binary search over sorted ``base_keys_ptr[0:base_count]``."""
    invalid_i64 = tl.full((), 0x7FFFFFFFFFFFFFFF, dtype=tl.int64)
    safe_base_count = tl.minimum(tl.maximum(base_count, 0), base_cap)
    lo = tl.zeros(target_i64.shape, dtype=tl.int32)
    hi = tl.full(target_i64.shape, safe_base_count, dtype=tl.int32)
    last_cap = tl.maximum(base_cap - 1, 0)
    for _ in tl.static_range(SEARCH_STEPS):
        mid = lo + ((hi - lo) >> 1)
        safe_mid = tl.minimum(mid, last_cap).to(tl.int64)
        load_mask = probe_mask & (mid < safe_base_count)
        val = tl.load(base_keys_ptr + safe_mid, mask=load_mask, other=invalid_i64)
        go_right = val < target_i64
        lo = tl.where(go_right, mid + 1, lo)
        hi = tl.where(go_right, hi, mid)
    safe_lo = tl.minimum(lo, last_cap).to(tl.int64)
    found_mask = probe_mask & (lo < safe_base_count)
    found_val = tl.load(base_keys_ptr + safe_lo, mask=found_mask, other=invalid_i64)
    in_base = found_mask & (found_val == target_i64)
    return in_base, lo


@triton.jit(
    do_not_specialize=[
        "n_elements",
        "topk",
        "pt_rows",
        "page_width",
        "pt_row_stride",
        "num_pages",
    ],
    do_not_specialize_on_alignment=["gi_ptr", "pt_ptr", "req_ptr", "out_ptr"],
)
def _encode_dcp_keys_kernel(
    gi_ptr,
    pt_ptr,
    req_ptr,
    out_ptr,
    n_elements,
    topk,
    pt_rows,
    page_width,
    pt_row_stride,
    num_pages,
    WORLD_SIZE: tl.constexpr,
    GROUP_RECORDS: tl.constexpr,
    LOCAL_PAGE_RECORDS: tl.constexpr,
    HAS_REQUEST_IDS: tl.constexpr,
    SHARED_PT_ROW: tl.constexpr,
    HAS_NUM_PAGES: tl.constexpr,
    USE_U32: tl.constexpr,
    U32_WIDE_PAGES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    idx = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    n_i64 = tl.zeros((), dtype=tl.int64) + n_elements
    mask = idx < n_i64

    g = tl.load(gi_ptr + idx, mask=mask, other=-1).to(tl.int64)
    valid = mask & (g >= 0)
    safe_g = tl.where(valid, g, 0)
    global_group = safe_g // GROUP_RECORDS
    owner = global_group % WORLD_SIZE
    cycle = global_group // WORLD_SIZE
    rem = safe_g - global_group * GROUP_RECORDS
    local_rec = cycle * GROUP_RECORDS + rem
    local_page = local_rec // LOCAL_PAGE_RECORDS
    off_in_page = local_rec - local_page * LOCAL_PAGE_RECORDS

    topk_i64 = tl.zeros((), dtype=tl.int64) + topk
    row = idx // topk_i64
    if HAS_REQUEST_IDS:
        pt_row = tl.load(req_ptr + row, mask=mask, other=-1).to(tl.int64)
    elif SHARED_PT_ROW:
        pt_row = tl.zeros((BLOCK,), dtype=tl.int64)
    else:
        pt_row = row

    pt_rows_i64 = tl.zeros((), dtype=tl.int64) + pt_rows
    page_width_i64 = tl.zeros((), dtype=tl.int64) + page_width
    pt_stride_i64 = tl.zeros((), dtype=tl.int64) + pt_row_stride
    in_bounds = (
        valid
        & (pt_row >= 0)
        & (pt_row < pt_rows_i64)
        & (local_page >= 0)
        & (local_page < page_width_i64)
    )
    safe_pt_row = tl.where(in_bounds, pt_row, 0)
    safe_lpage = tl.where(in_bounds, local_page, 0)
    pt_addr = safe_pt_row * pt_stride_i64 + safe_lpage
    phys_raw = tl.load(pt_ptr + pt_addr, mask=in_bounds, other=-1).to(tl.int64)

    page_mask_i64 = tl.full((), 0x7FFFFFFFFFFF, dtype=tl.int64)
    phys_ok = in_bounds & (phys_raw >= 0) & (phys_raw <= page_mask_i64)
    if HAS_NUM_PAGES:
        num_pages_i64 = tl.zeros((), dtype=tl.int64) + num_pages
        phys_ok = phys_ok & (phys_raw < num_pages_i64)
    oob_zero = (valid & (~phys_ok)).to(tl.int64)
    safe_phys = tl.where(phys_ok, phys_raw, 0)
    safe_off = tl.where(phys_ok, off_in_page, 0)

    if USE_U32:
        owner_shift_u32: tl.constexpr = 29 if U32_WIDE_PAGES else 27
        oob_bit_u32: tl.constexpr = 28 if U32_WIDE_PAGES else 26
        packed_u32 = (
            (owner << owner_shift_u32)
            | (oob_zero << oob_bit_u32)
            | (safe_phys << 7)
            | safe_off
        ).to(tl.int32)
        invalid_u32 = tl.full((), 0x7FFFFFFF, dtype=tl.int32)
        out_val = tl.where(valid, packed_u32, invalid_u32)
        tl.store(out_ptr + idx, out_val, mask=mask)
    else:
        packed_i64 = (owner << 58) | (oob_zero << 57) | (safe_phys << 10) | safe_off
        invalid_i64 = tl.full((), 0x7FFFFFFFFFFFFFFF, dtype=tl.int64)
        out_val = tl.where(valid, packed_i64, invalid_i64)
        tl.store(out_ptr + idx, out_val, mask=mask)


@triton.jit(
    do_not_specialize=["n_elements", "max_unique", "slot_offset"],
    do_not_specialize_on_alignment=[
        "sorted_keys_ptr",
        "orig_pos_ptr",
        "unique_keys_ptr",
        "unique_count_ptr",
        "total_unique_ptr",
        "rank_offsets_ptr",
        "scratch_indices_ptr",
        "overflow_ptr",
    ],
)
def _compact_single_cta_kernel(
    sorted_keys_ptr,
    orig_pos_ptr,
    unique_keys_ptr,
    unique_count_ptr,
    total_unique_ptr,
    rank_offsets_ptr,
    scratch_indices_ptr,
    overflow_ptr,
    n_elements,
    max_unique,
    slot_offset,
    WORLD_SIZE: tl.constexpr,
    USE_U32: tl.constexpr,
    U32_WIDE_PAGES: tl.constexpr,
    FILL_INVALID_TAIL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    invalid_i64 = tl.full((), 0x7FFFFFFFFFFFFFFF, dtype=tl.int64)
    invalid_key_i64 = (
        tl.full((), 0x7FFFFFFF, dtype=tl.int64) if USE_U32 else invalid_i64
    )
    invalid_load = tl.full((), 0x7FFFFFFF, dtype=tl.int32) if USE_U32 else invalid_i64
    owner_shift: tl.constexpr = (29 if U32_WIDE_PAGES else 27) if USE_U32 else 58
    owner_mask: tl.constexpr = (0x3 if U32_WIDE_PAGES else 0xF) if USE_U32 else 0x1F

    n_i64 = tl.zeros((), dtype=tl.int64) + n_elements
    max_u_i64 = tl.zeros((), dtype=tl.int64) + max_unique
    offs = tl.arange(0, BLOCK).to(tl.int64)

    # Pass 1: exact unique count across all chunks in this single CTA.
    total_unique = tl.zeros((), dtype=tl.int32)
    base = tl.zeros((), dtype=tl.int64)
    while base < n_i64:
        idx = base + offs
        in_b = idx < n_i64
        cur = tl.load(sorted_keys_ptr + idx, mask=in_b, other=invalid_load).to(tl.int64)
        prev_idx = idx - 1
        prev_b = in_b & (prev_idx >= 0)
        prev = tl.load(
            sorted_keys_ptr + tl.where(prev_b, prev_idx, 0),
            mask=prev_b,
            other=invalid_load,
        ).to(tl.int64)
        cur_owner = ((cur >> owner_shift) & owner_mask).to(tl.int32)
        is_valid = (
            in_b & (cur >= 0) & (cur != invalid_key_i64) & (cur_owner < WORLD_SIZE)
        )
        is_new = is_valid & ((idx == 0) | (cur != prev))
        total_unique = total_unique + tl.sum(is_new.to(tl.int32), axis=0)
        base = base + BLOCK

    overflow = total_unique > max_unique
    eff_unique = tl.where(overflow, 0, total_unique)
    tl.store(total_unique_ptr, total_unique)
    tl.store(unique_count_ptr, eff_unique)
    tl.store(overflow_ptr, overflow.to(tl.int1))
    if eff_unique == 0:
        for r in tl.static_range(WORLD_SIZE + 1):
            tl.store(rank_offsets_ptr + r, 0)

    # Pass 2: scatter unique_keys, emit rank_offsets transitions, invert scratch_indices.
    running_uid = tl.zeros((), dtype=tl.int32)
    base = tl.zeros((), dtype=tl.int64)
    while base < n_i64:
        idx = base + offs
        in_b = idx < n_i64
        cur = tl.load(sorted_keys_ptr + idx, mask=in_b, other=invalid_load).to(tl.int64)
        prev_idx = idx - 1
        prev_b = in_b & (prev_idx >= 0)
        prev = tl.load(
            sorted_keys_ptr + tl.where(prev_b, prev_idx, 0),
            mask=prev_b,
            other=invalid_load,
        ).to(tl.int64)
        cur_owner = ((cur >> owner_shift) & owner_mask).to(tl.int32)
        prev_owner_raw = ((prev >> owner_shift) & owner_mask).to(tl.int32)
        prev_valid = (
            prev_b
            & (prev >= 0)
            & (prev != invalid_key_i64)
            & (prev_owner_raw < WORLD_SIZE)
        )
        is_valid = (
            in_b & (cur >= 0) & (cur != invalid_key_i64) & (cur_owner < WORLD_SIZE)
        )
        is_new = is_valid & ((idx == 0) | (~prev_valid) | (cur != prev))
        local_uid = tl.cumsum(is_new.to(tl.int32), axis=0) - 1
        uid = running_uid + local_uid
        chunk_new = tl.sum(is_new.to(tl.int32), axis=0)

        if not overflow:
            key_i64 = _expand_key_to_i64(cur, USE_U32, U32_WIDE_PAGES)
            write_u = is_new & (uid < max_unique)
            tl.store(unique_keys_ptr + uid.to(tl.int64), key_i64, mask=write_u)

            if eff_unique > 0:
                prev_owner = tl.where(
                    (idx == 0) | (~prev_valid),
                    -1,
                    prev_owner_raw,
                )
                for r in tl.static_range(WORLD_SIZE + 1):
                    hit_trans = is_new & (prev_owner < r) & (r <= cur_owner)
                    if tl.sum(hit_trans.to(tl.int32), axis=0) > 0:
                        val_r = tl.sum(tl.where(hit_trans, uid, 0), axis=0)
                        tl.store(rank_offsets_ptr + r, val_r)
                    hit_tail = is_new & (uid == (eff_unique - 1)) & (cur_owner < r)
                    if tl.sum(hit_tail.to(tl.int32), axis=0) > 0:
                        tl.store(rank_offsets_ptr + r, eff_unique)

        orig = tl.load(orig_pos_ptr + idx, mask=in_b, other=0).to(tl.int64)
        remap_ok = is_valid & (~overflow)
        remap_val = tl.where(remap_ok, uid + slot_offset, -1).to(tl.int32)
        tl.store(scratch_indices_ptr + orig, remap_val, mask=in_b)
        running_uid = running_uid + chunk_new
        base = base + BLOCK

    if FILL_INVALID_TAIL:
        # Tail-fill unique_keys[eff_unique : max_unique] with DCP_DEDUP_INVALID_KEY.
        eff_i64 = eff_unique.to(tl.int64)
        out_base = (eff_i64 // BLOCK) * BLOCK
        while out_base < max_u_i64:
            o_idx = out_base + offs
            t_mask = (o_idx >= eff_i64) & (o_idx < max_u_i64)
            tl.store(unique_keys_ptr + o_idx, invalid_i64, mask=t_mask)
            out_base = out_base + BLOCK


@triton.jit(
    do_not_specialize=["n_elements", "num_blocks"],
    do_not_specialize_on_alignment=[
        "sorted_keys_ptr",
        "block_counts_ptr",
        "block_rank_counts_ptr",
    ],
)
def _compact_pass1_counts_kernel(
    sorted_keys_ptr,
    block_counts_ptr,
    block_rank_counts_ptr,
    n_elements,
    num_blocks,
    WORLD_SIZE: tl.constexpr,
    USE_U32: tl.constexpr,
    U32_WIDE_PAGES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    invalid_i64 = tl.full((), 0x7FFFFFFFFFFFFFFF, dtype=tl.int64)
    invalid_key_i64 = (
        tl.full((), 0x7FFFFFFF, dtype=tl.int64) if USE_U32 else invalid_i64
    )
    invalid_load = tl.full((), 0x7FFFFFFF, dtype=tl.int32) if USE_U32 else invalid_i64
    owner_shift: tl.constexpr = (29 if U32_WIDE_PAGES else 27) if USE_U32 else 58
    owner_mask: tl.constexpr = (0x3 if U32_WIDE_PAGES else 0xF) if USE_U32 else 0x1F

    pid = tl.program_id(0).to(tl.int64)
    n_i64 = tl.zeros((), dtype=tl.int64) + n_elements
    nb_i64 = tl.zeros((), dtype=tl.int64) + num_blocks
    idx = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    in_b = idx < n_i64

    cur = tl.load(sorted_keys_ptr + idx, mask=in_b, other=invalid_load).to(tl.int64)
    prev_idx = idx - 1
    prev_b = in_b & (prev_idx >= 0)
    prev = tl.load(
        sorted_keys_ptr + tl.where(prev_b, prev_idx, 0),
        mask=prev_b,
        other=invalid_load,
    ).to(tl.int64)
    cur_owner = ((cur >> owner_shift) & owner_mask).to(tl.int32)
    is_valid = in_b & (cur >= 0) & (cur != invalid_key_i64) & (cur_owner < WORLD_SIZE)
    is_new = is_valid & ((idx == 0) | (cur != prev))

    tl.store(block_counts_ptr + pid, tl.sum(is_new.to(tl.int32), axis=0))
    for r in tl.static_range(WORLD_SIZE):
        cnt_r = tl.sum((is_new & (cur_owner == r)).to(tl.int32), axis=0)
        tl.store(block_rank_counts_ptr + r * nb_i64 + pid, cnt_r)


@triton.jit(
    do_not_specialize=["n_elements", "num_blocks", "max_unique", "slot_offset"],
    do_not_specialize_on_alignment=[
        "sorted_keys_ptr",
        "orig_pos_ptr",
        "block_counts_ptr",
        "block_rank_counts_ptr",
        "unique_keys_ptr",
        "unique_count_ptr",
        "total_unique_ptr",
        "rank_offsets_ptr",
        "scratch_indices_ptr",
        "overflow_ptr",
    ],
)
def _compact_pass2_scatter_kernel(
    sorted_keys_ptr,
    orig_pos_ptr,
    block_counts_ptr,
    block_rank_counts_ptr,
    unique_keys_ptr,
    unique_count_ptr,
    total_unique_ptr,
    rank_offsets_ptr,
    scratch_indices_ptr,
    overflow_ptr,
    n_elements,
    num_blocks,
    max_unique,
    slot_offset,
    WORLD_SIZE: tl.constexpr,
    USE_U32: tl.constexpr,
    U32_WIDE_PAGES: tl.constexpr,
    FILL_INVALID_TAIL: tl.constexpr,
    BLOCK: tl.constexpr,
    NUM_BLOCKS_PAD: tl.constexpr,
):
    invalid_i64 = tl.full((), 0x7FFFFFFFFFFFFFFF, dtype=tl.int64)
    invalid_key_i64 = (
        tl.full((), 0x7FFFFFFF, dtype=tl.int64) if USE_U32 else invalid_i64
    )
    invalid_load = tl.full((), 0x7FFFFFFF, dtype=tl.int32) if USE_U32 else invalid_i64
    owner_shift: tl.constexpr = (29 if U32_WIDE_PAGES else 27) if USE_U32 else 58
    owner_mask: tl.constexpr = (0x3 if U32_WIDE_PAGES else 0xF) if USE_U32 else 0x1F

    pid_i32 = tl.program_id(0)
    pid = pid_i32.to(tl.int64)
    n_i64 = tl.zeros((), dtype=tl.int64) + n_elements
    nb_i64 = tl.zeros((), dtype=tl.int64) + num_blocks
    max_u_i64 = tl.zeros((), dtype=tl.int64) + max_unique

    bc_offs = tl.arange(0, NUM_BLOCKS_PAD)
    bc_mask = bc_offs < num_blocks
    bc = tl.load(block_counts_ptr + bc_offs.to(tl.int64), mask=bc_mask, other=0)
    total_unique = tl.sum(bc, axis=0)
    overflow = total_unique > max_unique
    eff_unique = tl.where(overflow, 0, total_unique)
    base_uid = tl.sum(tl.where(bc_offs < pid_i32, bc, 0), axis=0)

    if pid_i32 == 0:
        tl.store(total_unique_ptr, total_unique)
        tl.store(unique_count_ptr, eff_unique)
        tl.store(overflow_ptr, overflow.to(tl.int1))
        running = tl.zeros((), dtype=tl.int32)
        tl.store(rank_offsets_ptr + 0, 0)
        for r in tl.static_range(WORLD_SIZE):
            rc = tl.load(
                block_rank_counts_ptr + r * nb_i64 + bc_offs.to(tl.int64),
                mask=bc_mask,
                other=0,
            )
            r_total = tl.sum(rc, axis=0)
            running = running + tl.where(overflow, 0, r_total)
            tl.store(rank_offsets_ptr + (r + 1), running)

    offs = tl.arange(0, BLOCK).to(tl.int64)
    if pid_i32 < num_blocks:
        idx = pid * BLOCK + offs
        in_b = idx < n_i64
        cur = tl.load(sorted_keys_ptr + idx, mask=in_b, other=invalid_load).to(tl.int64)
        prev_idx = idx - 1
        prev_b = in_b & (prev_idx >= 0)
        prev = tl.load(
            sorted_keys_ptr + tl.where(prev_b, prev_idx, 0),
            mask=prev_b,
            other=invalid_load,
        ).to(tl.int64)
        cur_owner = ((cur >> owner_shift) & owner_mask).to(tl.int32)
        is_valid = (
            in_b & (cur >= 0) & (cur != invalid_key_i64) & (cur_owner < WORLD_SIZE)
        )
        is_new = is_valid & ((idx == 0) | (cur != prev))
        uid = base_uid + tl.cumsum(is_new.to(tl.int32), axis=0) - 1

        if not overflow:
            key_i64 = _expand_key_to_i64(cur, USE_U32, U32_WIDE_PAGES)
            write_u = is_new & (uid < max_unique)
            tl.store(unique_keys_ptr + uid.to(tl.int64), key_i64, mask=write_u)

        orig = tl.load(orig_pos_ptr + idx, mask=in_b, other=0).to(tl.int64)
        remap_ok = is_valid & (~overflow)
        remap_val = tl.where(remap_ok, uid + slot_offset, -1).to(tl.int32)
        tl.store(scratch_indices_ptr + orig, remap_val, mask=in_b)

    if FILL_INVALID_TAIL:
        # Parallel tail fill over disjoint output indices [eff_unique, max_unique).
        o_idx = pid * BLOCK + offs
        eff_i64 = eff_unique.to(tl.int64)
        t_mask = (o_idx >= eff_i64) & (o_idx < max_u_i64)
        tl.store(unique_keys_ptr + o_idx, invalid_i64, mask=t_mask)


@triton.jit(
    do_not_specialize=["n_elements", "num_blocks", "base_cap"],
    do_not_specialize_on_alignment=[
        "sorted_keys_ptr",
        "base_keys_ptr",
        "base_count_ptr",
        "carry_valid_ptr",
        "block_counts_all_ptr",
        "block_counts_miss_ptr",
        "block_rank_all_ptr",
        "block_rank_miss_ptr",
    ],
)
def _compact_l20_delta_pass1_kernel(
    sorted_keys_ptr,
    base_keys_ptr,
    base_count_ptr,
    carry_valid_ptr,
    block_counts_all_ptr,
    block_counts_miss_ptr,
    block_rank_all_ptr,
    block_rank_miss_ptr,
    n_elements,
    num_blocks,
    base_cap,
    WORLD_SIZE: tl.constexpr,
    USE_U32: tl.constexpr,
    U32_WIDE_PAGES: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    invalid_i64 = tl.full((), 0x7FFFFFFFFFFFFFFF, dtype=tl.int64)
    invalid_key_i64 = (
        tl.full((), 0x7FFFFFFF, dtype=tl.int64) if USE_U32 else invalid_i64
    )
    invalid_load = tl.full((), 0x7FFFFFFF, dtype=tl.int32) if USE_U32 else invalid_i64
    owner_shift: tl.constexpr = (29 if U32_WIDE_PAGES else 27) if USE_U32 else 58
    owner_mask: tl.constexpr = (0x3 if U32_WIDE_PAGES else 0xF) if USE_U32 else 0x1F

    pid = tl.program_id(0).to(tl.int64)
    n_i64 = tl.zeros((), dtype=tl.int64) + n_elements
    nb_i64 = tl.zeros((), dtype=tl.int64) + num_blocks
    idx = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    in_b = idx < n_i64

    cur = tl.load(sorted_keys_ptr + idx, mask=in_b, other=invalid_load).to(tl.int64)
    prev_idx = idx - 1
    prev_b = in_b & (prev_idx >= 0)
    prev = tl.load(
        sorted_keys_ptr + tl.where(prev_b, prev_idx, 0),
        mask=prev_b,
        other=invalid_load,
    ).to(tl.int64)
    cur_owner = ((cur >> owner_shift) & owner_mask).to(tl.int32)
    is_valid = in_b & (cur >= 0) & (cur != invalid_key_i64) & (cur_owner < WORLD_SIZE)
    is_new = is_valid & ((idx == 0) | (cur != prev))

    carry_valid = tl.load(carry_valid_ptr).to(tl.int32)
    base_count = tl.load(base_count_ptr).to(tl.int32)
    if carry_valid != 0:
        key_i64 = _expand_key_to_i64(cur, USE_U32, U32_WIDE_PAGES)
        in_base, _ = _probe_base_keys(
            key_i64, is_new, base_keys_ptr, base_count, base_cap, SEARCH_STEPS
        )
        is_new_miss = is_new & (~in_base)
    else:
        is_new_miss = is_new

    tl.store(block_counts_all_ptr + pid, tl.sum(is_new.to(tl.int32), axis=0))
    tl.store(block_counts_miss_ptr + pid, tl.sum(is_new_miss.to(tl.int32), axis=0))
    for r in tl.static_range(WORLD_SIZE):
        cnt_all = tl.sum((is_new & (cur_owner == r)).to(tl.int32), axis=0)
        cnt_miss = tl.sum((is_new_miss & (cur_owner == r)).to(tl.int32), axis=0)
        tl.store(block_rank_all_ptr + r * nb_i64 + pid, cnt_all)
        tl.store(block_rank_miss_ptr + r * nb_i64 + pid, cnt_miss)


@triton.jit(
    do_not_specialize=[
        "n_elements",
        "num_blocks",
        "base_cap",
        "base_offset",
        "delta_offset",
        "delta_cap",
        "fallback_offset",
        "slot_capacity",
    ],
    do_not_specialize_on_alignment=[
        "sorted_keys_ptr",
        "orig_pos_ptr",
        "base_keys_ptr",
        "base_count_ptr",
        "carry_valid_ptr",
        "block_counts_all_ptr",
        "block_counts_miss_ptr",
        "block_rank_all_ptr",
        "block_rank_miss_ptr",
        "active_unique_keys_ptr",
        "active_rank_offsets_ptr",
        "active_unique_count_ptr",
        "active_dst_offset_ptr",
        "scratch_indices_ptr",
        "used_carry_ptr",
        "delta_overflow_ptr",
        "total_all_ptr",
        "total_miss_ptr",
    ],
)
def _compact_l20_delta_pass2_kernel(
    sorted_keys_ptr,
    orig_pos_ptr,
    base_keys_ptr,
    base_count_ptr,
    carry_valid_ptr,
    block_counts_all_ptr,
    block_counts_miss_ptr,
    block_rank_all_ptr,
    block_rank_miss_ptr,
    active_unique_keys_ptr,
    active_rank_offsets_ptr,
    active_unique_count_ptr,
    active_dst_offset_ptr,
    scratch_indices_ptr,
    used_carry_ptr,
    delta_overflow_ptr,
    total_all_ptr,
    total_miss_ptr,
    n_elements,
    num_blocks,
    base_cap,
    base_offset,
    delta_offset,
    delta_cap,
    fallback_offset,
    slot_capacity,
    WORLD_SIZE: tl.constexpr,
    USE_U32: tl.constexpr,
    U32_WIDE_PAGES: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    BLOCK: tl.constexpr,
    NUM_BLOCKS_PAD: tl.constexpr,
):
    invalid_i64 = tl.full((), 0x7FFFFFFFFFFFFFFF, dtype=tl.int64)
    invalid_key_i64 = (
        tl.full((), 0x7FFFFFFF, dtype=tl.int64) if USE_U32 else invalid_i64
    )
    invalid_load = tl.full((), 0x7FFFFFFF, dtype=tl.int32) if USE_U32 else invalid_i64
    owner_shift: tl.constexpr = (29 if U32_WIDE_PAGES else 27) if USE_U32 else 58
    owner_mask: tl.constexpr = (0x3 if U32_WIDE_PAGES else 0xF) if USE_U32 else 0x1F

    pid_i32 = tl.program_id(0)
    pid = pid_i32.to(tl.int64)
    n_i64 = tl.zeros((), dtype=tl.int64) + n_elements
    nb_i64 = tl.zeros((), dtype=tl.int64) + num_blocks
    cap_i64 = tl.zeros((), dtype=tl.int64) + slot_capacity

    bc_offs = tl.arange(0, NUM_BLOCKS_PAD)
    bc_mask = bc_offs < num_blocks
    bc_all = tl.load(block_counts_all_ptr + bc_offs.to(tl.int64), mask=bc_mask, other=0)
    bc_miss = tl.load(
        block_counts_miss_ptr + bc_offs.to(tl.int64), mask=bc_mask, other=0
    )
    total_all = tl.sum(bc_all, axis=0)
    total_miss = tl.sum(bc_miss, axis=0)

    carry_valid = tl.load(carry_valid_ptr).to(tl.int32)
    base_count = tl.load(base_count_ptr).to(tl.int32)
    used_carry = (carry_valid != 0) & (total_miss <= delta_cap)
    delta_overflow = (carry_valid != 0) & (total_miss > delta_cap)
    active_total = tl.where(used_carry, total_miss, total_all)
    active_dst_off = tl.where(used_carry, delta_offset, fallback_offset)
    bc_active = tl.where(used_carry, bc_miss, bc_all)
    base_uid = tl.sum(tl.where(bc_offs < pid_i32, bc_active, 0), axis=0)

    if pid_i32 == 0:
        tl.store(used_carry_ptr, used_carry.to(tl.int1))
        tl.store(delta_overflow_ptr, delta_overflow.to(tl.int1))
        tl.store(total_all_ptr, total_all)
        tl.store(total_miss_ptr, total_miss)
        tl.store(active_unique_count_ptr, active_total)
        tl.store(active_dst_offset_ptr, active_dst_off)

        running = tl.zeros((), dtype=tl.int32)
        tl.store(active_rank_offsets_ptr + 0, 0)
        for r in tl.static_range(WORLD_SIZE):
            rc_all = tl.load(
                block_rank_all_ptr + r * nb_i64 + bc_offs.to(tl.int64),
                mask=bc_mask,
                other=0,
            )
            rc_miss = tl.load(
                block_rank_miss_ptr + r * nb_i64 + bc_offs.to(tl.int64),
                mask=bc_mask,
                other=0,
            )
            r_total = tl.sum(tl.where(used_carry, rc_miss, rc_all), axis=0)
            running = running + r_total
            tl.store(active_rank_offsets_ptr + (r + 1), running)

    offs = tl.arange(0, BLOCK).to(tl.int64)
    if pid_i32 < num_blocks:
        idx = pid * BLOCK + offs
        in_b = idx < n_i64
        cur = tl.load(sorted_keys_ptr + idx, mask=in_b, other=invalid_load).to(tl.int64)
        prev_idx = idx - 1
        prev_b = in_b & (prev_idx >= 0)
        prev = tl.load(
            sorted_keys_ptr + tl.where(prev_b, prev_idx, 0),
            mask=prev_b,
            other=invalid_load,
        ).to(tl.int64)
        cur_owner = ((cur >> owner_shift) & owner_mask).to(tl.int32)
        is_valid = (
            in_b & (cur >= 0) & (cur != invalid_key_i64) & (cur_owner < WORLD_SIZE)
        )
        is_new = is_valid & ((idx == 0) | (cur != prev))
        key_i64 = _expand_key_to_i64(cur, USE_U32, U32_WIDE_PAGES)
        orig = tl.load(orig_pos_ptr + idx, mask=in_b, other=0).to(tl.int64)

        if used_carry:
            in_base, base_pos = _probe_base_keys(
                key_i64, is_valid, base_keys_ptr, base_count, base_cap, SEARCH_STEPS
            )
            active_new = is_new & (~in_base)
            uid = base_uid + tl.cumsum(active_new.to(tl.int32), axis=0) - 1
            write_u = active_new & (uid < slot_capacity)
            tl.store(active_unique_keys_ptr + uid.to(tl.int64), key_i64, mask=write_u)
            hit_slot = base_offset + base_pos
            miss_slot = delta_offset + uid
            remap_val = tl.where(
                is_valid, tl.where(in_base, hit_slot, miss_slot), -1
            ).to(tl.int32)
            tl.store(scratch_indices_ptr + orig, remap_val, mask=in_b)
        else:
            uid = base_uid + tl.cumsum(is_new.to(tl.int32), axis=0) - 1
            write_u = is_new & (uid < slot_capacity)
            tl.store(active_unique_keys_ptr + uid.to(tl.int64), key_i64, mask=write_u)
            remap_val = tl.where(is_valid, fallback_offset + uid, -1).to(tl.int32)
            tl.store(scratch_indices_ptr + orig, remap_val, mask=in_b)

    # Parallel tail fill over disjoint output indices [active_total, slot_capacity).
    o_idx = pid * BLOCK + offs
    act_i64 = active_total.to(tl.int64)
    t_mask = (o_idx >= act_i64) & (o_idx < cap_i64)
    tl.store(active_unique_keys_ptr + o_idx, invalid_i64, mask=t_mask)


def _encode_keys_pytorch(
    global_indices: torch.Tensor,
    page_table: torch.Tensor,
    *,
    world_size: int,
    group_records: int,
    local_page_records: int,
    request_ids: torch.Tensor | None,
    num_pages: int | None,
    use_u32: bool,
    u32_wide_pages: bool | None = None,
) -> torch.Tensor:
    rows, topk = (int(v) for v in global_indices.shape)
    pt_rows, page_width = (int(v) for v in page_table.shape)
    device = global_indices.device

    g_i64 = global_indices.to(torch.int64)
    valid = g_i64 >= 0
    safe_g = torch.where(valid, g_i64, torch.zeros_like(g_i64))
    global_group = torch.div(safe_g, int(group_records), rounding_mode="trunc")
    owner = global_group % int(world_size)
    cycle = torch.div(global_group, int(world_size), rounding_mode="trunc")
    rem = safe_g - global_group * int(group_records)
    local_rec = cycle * int(group_records) + rem
    local_page = torch.div(local_rec, int(local_page_records), rounding_mode="trunc")
    off_in_page = local_rec - local_page * int(local_page_records)

    if request_ids is not None:
        pt_row = request_ids.to(torch.int64).unsqueeze(1).expand(rows, topk)
    elif pt_rows == 1:
        pt_row = torch.zeros((rows, topk), dtype=torch.int64, device=device)
    else:
        pt_row = (
            torch.arange(rows, dtype=torch.int64, device=device)
            .unsqueeze(1)
            .expand(rows, topk)
        )

    in_bounds = (
        valid
        & (pt_row >= 0)
        & (pt_row < pt_rows)
        & (local_page >= 0)
        & (local_page < page_width)
    )
    if pt_rows > 0 and page_width > 0 and rows > 0 and topk > 0:
        safe_pt_row = pt_row.clamp(0, pt_rows - 1)
        safe_lpage = local_page.clamp(0, page_width - 1)
        phys_raw = page_table[safe_pt_row, safe_lpage].to(torch.int64)
    else:
        phys_raw = torch.full((rows, topk), -1, dtype=torch.int64, device=device)

    phys_ok = in_bounds & (phys_raw >= 0) & (phys_raw <= DCP_DEDUP_PAGE_MASK)
    if num_pages is not None:
        phys_ok = phys_ok & (phys_raw < int(num_pages))
    oob_zero = (valid & (~phys_ok)).to(torch.int64)
    safe_phys = torch.where(phys_ok, phys_raw, torch.zeros_like(phys_raw))
    safe_off = torch.where(phys_ok, off_in_page, torch.zeros_like(off_in_page))

    if use_u32:
        _, _, oob_bit, owner_shift, _, _ = resolve_u32_key_layout(
            world_size=world_size,
            u32_wide_pages=u32_wide_pages,
        )
        packed = (
            (owner << owner_shift)
            | (oob_zero << oob_bit)
            | (safe_phys << DCP_DEDUP_U32_OFF_BITS)
            | safe_off
        ).to(torch.int32)
        invalid_fill = torch.full_like(packed, DCP_DEDUP_U32_INVALID_KEY)
        return torch.where(valid, packed, invalid_fill).reshape(-1).contiguous()

    packed = (
        (owner << DCP_DEDUP_OWNER_SHIFT)
        | (oob_zero << DCP_DEDUP_OOB_BIT)
        | (safe_phys << DCP_DEDUP_OFF_BITS)
        | safe_off
    )
    invalid_fill = torch.full_like(packed, DCP_DEDUP_INVALID_KEY)
    return torch.where(valid, packed, invalid_fill).reshape(-1).contiguous()


def _expand_u32_keys_pytorch(
    keys_u32: torch.Tensor,
    *,
    world_size: int = DCP_DEDUP_U32_MAX_WORLD,
    u32_wide_pages: bool | None = False,
) -> torch.Tensor:
    _, page_bits, oob_bit, owner_shift, owner_mask, _ = resolve_u32_key_layout(
        world_size=world_size,
        u32_wide_pages=u32_wide_pages,
    )
    k = keys_u32.to(torch.int64)
    valid = (k >= 0) & (k != DCP_DEDUP_U32_INVALID_KEY)
    owner = (k >> owner_shift) & owner_mask
    oob = (k >> oob_bit) & 1
    phys = (k >> DCP_DEDUP_U32_OFF_BITS) & ((1 << page_bits) - 1)
    off = k & ((1 << DCP_DEDUP_U32_OFF_BITS) - 1)
    expanded = (
        (owner << DCP_DEDUP_OWNER_SHIFT)
        | (oob << DCP_DEDUP_OOB_BIT)
        | (phys << DCP_DEDUP_OFF_BITS)
        | off
    )
    return torch.where(
        valid, expanded, torch.full_like(expanded, DCP_DEDUP_INVALID_KEY)
    )


def _compact_encoded_pytorch(
    keys: torch.Tensor,
    *,
    rows: int,
    topk: int,
    world_size: int,
    max_unique: int,
    slot_offset: int,
    u32_wide_pages: bool | None = False,
    scratch_indices_out: torch.Tensor | None = None,
    fill_invalid_tail: bool = True,
    _skip_canonicalize: bool = False,
) -> DCPDedupCompactResult:
    fill_tail = bool(fill_invalid_tail)
    cap = int(max_unique)
    w = int(world_size)
    offset = int(slot_offset)
    n = int(rows) * int(topk)
    device = keys.device
    if n == 0:
        scratch_out = (
            scratch_indices_out
            if scratch_indices_out is not None
            else torch.full((rows, topk), -1, dtype=torch.int32, device=device)
        )
        return DCPDedupCompactResult(
            unique_keys=torch.full(
                (cap,), DCP_DEDUP_INVALID_KEY, dtype=torch.int64, device=device
            ),
            unique_count=torch.zeros((1,), dtype=torch.int32, device=device),
            total_unique=torch.zeros((1,), dtype=torch.int32, device=device),
            rank_offsets=torch.zeros((w + 1,), dtype=torch.int32, device=device),
            scratch_indices=scratch_out,
            overflow=torch.zeros((1,), dtype=torch.bool, device=device),
            slot_offset=offset,
            max_unique=cap,
            world_size=w,
            rows=rows,
            topk=topk,
            keys_sorted=True,
            tail_filled=fill_tail,
        )

    canon_keys = (
        keys.contiguous()
        if _skip_canonicalize
        else _canonicalize_packed_keys(
            keys, world_size=w, u32_wide_pages=u32_wide_pages
        )
    )
    keys_i64 = (
        _expand_u32_keys_pytorch(
            canon_keys, world_size=w, u32_wide_pages=u32_wide_pages
        )
        if canon_keys.dtype == torch.int32
        else canon_keys.to(torch.int64)
    )
    sorted_keys, orig_pos = torch.sort(keys_i64, dim=0, stable=False)
    is_valid = sorted_keys != DCP_DEDUP_INVALID_KEY
    if n > 1:
        is_new = torch.cat(
            (is_valid[:1], is_valid[1:] & (sorted_keys[1:] != sorted_keys[:-1])),
            dim=0,
        )
    else:
        is_new = is_valid
    uid_sorted = torch.cumsum(is_new.to(torch.int64), dim=0) - 1
    total_unique_i64 = is_new.sum(dtype=torch.int64).view(1)
    overflow = total_unique_i64 > cap
    no_overflow = ~overflow

    can_write = is_new & no_overflow & (uid_sorted < cap)
    sink = torch.full_like(uid_sorted, cap)
    dst_idx = torch.where(can_write, uid_sorted, sink)
    unique_ext = torch.full(
        (cap + 1,), DCP_DEDUP_INVALID_KEY, dtype=torch.int64, device=device
    )
    unique_ext.scatter_(0, dst_idx, sorted_keys)
    unique_keys = unique_ext[:cap].contiguous()

    owners_sorted = (sorted_keys >> DCP_DEDUP_OWNER_SHIFT) & 0x1F
    rank_counts = torch.stack(
        [(can_write & (owners_sorted == p)).sum(dtype=torch.int32) for p in range(w)],
        dim=0,
    )
    rank_offsets = torch.cat(
        (
            torch.zeros((1,), dtype=torch.int32, device=device),
            torch.cumsum(rank_counts, dim=0, dtype=torch.int32),
        ),
        dim=0,
    )
    unique_count = rank_offsets[-1:].clone()

    remap_valid = is_valid & no_overflow
    remap_vals = torch.where(
        remap_valid,
        (uid_sorted + offset).to(torch.int32),
        torch.full_like(uid_sorted, -1, dtype=torch.int32),
    )
    if scratch_indices_out is not None:
        scratch_flat = scratch_indices_out.view(-1)
        scratch_flat.fill_(-1)
        scratch_flat.scatter_(0, orig_pos, remap_vals)
        scratch_out = scratch_indices_out
    else:
        scratch_flat = torch.full((n,), -1, dtype=torch.int32, device=device)
        scratch_flat.scatter_(0, orig_pos, remap_vals)
        scratch_out = scratch_flat.view(rows, topk).contiguous()

    return DCPDedupCompactResult(
        unique_keys=unique_keys,
        unique_count=unique_count,
        total_unique=total_unique_i64.to(torch.int32),
        rank_offsets=rank_offsets,
        scratch_indices=scratch_out,
        overflow=overflow,
        slot_offset=offset,
        max_unique=cap,
        world_size=w,
        rows=rows,
        topk=topk,
        keys_sorted=True,
        tail_filled=fill_tail,
    )


def _validate_encode_inputs(
    global_indices: torch.Tensor,
    page_table: torch.Tensor,
    *,
    world_size: int,
    group_records: int,
    local_page_records: int,
    request_ids: torch.Tensor | None,
    num_pages: int | None,
) -> tuple[int, int, int, int]:
    if global_indices.ndim != 2 or global_indices.dtype not in (
        torch.int32,
        torch.int64,
    ):
        raise ValueError(
            f"global_indices must be 2D int32/int64 [rows, topk], "
            f"got {global_indices.dtype} {tuple(global_indices.shape)}"
        )
    if page_table.ndim != 2 or page_table.dtype not in (torch.int32, torch.int64):
        raise ValueError(
            f"page_table must be 2D int32/int64 [pt_rows, page_width], "
            f"got {page_table.dtype} {tuple(page_table.shape)}"
        )
    w = int(world_size)
    g_rec = int(group_records)
    p_rec = int(local_page_records)
    if not 1 <= w <= DCP_DEDUP_MAX_WORLD:
        raise ValueError(
            f"world_size must be in [1, {DCP_DEDUP_MAX_WORLD}], got {world_size}"
        )
    if g_rec <= 0:
        raise ValueError(f"group_records must be positive, got {group_records}")
    if not 0 < p_rec <= (1 << DCP_DEDUP_OFF_BITS):
        raise ValueError(
            f"local_page_records must be in (0, {1 << DCP_DEDUP_OFF_BITS}], "
            f"got {local_page_records}"
        )
    if num_pages is not None and int(num_pages) < 0:
        raise ValueError(f"num_pages must be non-negative, got {num_pages}")
    rows, topk = (int(v) for v in global_indices.shape)
    pt_rows, page_width = (int(v) for v in page_table.shape)
    device = global_indices.device
    if page_table.device != device:
        raise ValueError("page_table device must match global_indices device")
    if request_ids is not None:
        if (
            request_ids.ndim != 1
            or int(request_ids.shape[0]) != rows
            or request_ids.dtype not in (torch.int32, torch.int64)
            or request_ids.device != device
        ):
            raise ValueError(
                f"request_ids must be 1D int32/int64 ({rows},) on {device}"
            )
    elif pt_rows not in (1, rows) and rows > 0:
        raise ValueError(
            f"page_table must have 1 shared row or {rows} rows when request_ids is None, got {pt_rows}"
        )
    return rows, topk, pt_rows, page_width


def encode_dcp_physical_keys_gpu(
    global_indices: torch.Tensor,
    page_table: torch.Tensor,
    *,
    world_size: int,
    group_records: int,
    local_page_records: int,
    request_ids: torch.Tensor | None = None,
    num_pages: int | None = None,
    use_u32: bool = False,
    u32_wide_pages: bool | None = False,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Encode ``global_indices [rows, topk]`` into flat physical keys using 1 Triton kernel on CUDA.

    When ``use_u32=True``, ``u32_wide_pages`` defaults to ``False`` (standard
    4-bit owner / 19-bit page layout for up to ``524,288`` pages) so callers
    sharing raw ``int32`` key buffers preserve the 19-bit wire format unless
    they explicitly pass ``u32_wide_pages=True`` (or ``None`` for auto-selection).
    """
    rows, topk, pt_rows, page_width = _validate_encode_inputs(
        global_indices,
        page_table,
        world_size=world_size,
        group_records=group_records,
        local_page_records=local_page_records,
        request_ids=request_ids,
        num_pages=num_pages,
    )
    if use_u32:
        if not can_use_u32_physical_key(
            world_size=world_size,
            num_pages=num_pages,
            local_page_records=local_page_records,
            u32_wide_pages=u32_wide_pages,
        ):
            wide_req = u32_wide_pages is True or (
                u32_wide_pages is None
                and int(world_size) <= DCP_DEDUP_U32_WIDE_MAX_WORLD
            )
            max_w = (
                DCP_DEDUP_U32_WIDE_MAX_WORLD if wide_req else DCP_DEDUP_U32_MAX_WORLD
            )
            max_p = (
                DCP_DEDUP_U32_WIDE_MAX_PAGES if wide_req else DCP_DEDUP_U32_MAX_PAGES
            )
            raise ValueError(
                f"use_u32=True requires world_size <= {max_w}, "
                f"num_pages <= {max_p}, local_page_records <= {DCP_DEDUP_U32_MAX_OFF}"
            )
        u32_wide, _, _, _, _, _ = resolve_u32_key_layout(
            world_size=world_size,
            u32_wide_pages=u32_wide_pages,
        )
    else:
        u32_wide = False

    n = rows * topk
    out_dtype = torch.int32 if use_u32 else torch.int64
    device = global_indices.device
    if out is not None:
        if (
            tuple(out.shape) != (n,)
            or out.dtype != out_dtype
            or not out.is_contiguous()
            or out.device != device
        ):
            raise ValueError(f"out must be contiguous {out_dtype} ({n},) on {device}")
        if (
            _tensors_overlap_storage(out, global_indices)
            or _tensors_overlap_storage(out, page_table)
            or (request_ids is not None and _tensors_overlap_storage(out, request_ids))
        ):
            raise ValueError(
                "out must not alias global_indices, page_table, or request_ids"
            )
    if n == 0:
        if out is not None:
            return out
        return torch.empty((0,), dtype=out_dtype, device=device)

    if device.type != "cuda":
        res = _encode_keys_pytorch(
            global_indices,
            page_table,
            world_size=world_size,
            group_records=group_records,
            local_page_records=local_page_records,
            request_ids=request_ids,
            num_pages=num_pages,
            use_u32=use_u32,
            u32_wide_pages=u32_wide if use_u32 else None,
        )
        if out is not None:
            out.copy_(res)
            return out
        return res

    with torch.cuda.device(device):
        gi_c = global_indices.contiguous()
        pt_c = (
            page_table
            if (page_table.stride(1) == 1 and page_table.stride(0) >= 0)
            else page_table.contiguous()
        )
        req_c = (
            request_ids.contiguous()
            if request_ids is not None
            else gi_c  # unused placeholder when HAS_REQUEST_IDS=False
        )
        out_t = (
            torch.empty((n,), dtype=out_dtype, device=device) if out is None else out
        )

        block = 512 if n <= 2048 else 1024
        grid = ((n + block - 1) // block,)
        _encode_dcp_keys_kernel[grid](
            gi_c,
            pt_c,
            req_c,
            out_t,
            n,
            topk,
            pt_rows,
            page_width,
            int(pt_c.stride(0)),
            0 if num_pages is None else int(num_pages),
            WORLD_SIZE=int(world_size),
            GROUP_RECORDS=int(group_records),
            LOCAL_PAGE_RECORDS=int(local_page_records),
            HAS_REQUEST_IDS=request_ids is not None,
            SHARED_PT_ROW=(request_ids is None and pt_rows == 1),
            HAS_NUM_PAGES=num_pages is not None,
            USE_U32=bool(use_u32),
            U32_WIDE_PAGES=bool(u32_wide),
            BLOCK=block,
            num_warps=4 if block <= 512 else 8,
        )
    return out_t


def compact_encoded_dcp_keys_gpu(
    keys: torch.Tensor,
    *,
    rows: int,
    topk: int,
    world_size: int,
    max_unique: int,
    slot_offset: int = 0,
    u32_wide_pages: bool | None = False,
    scratch_indices_out: torch.Tensor | None = None,
    fill_invalid_tail: bool = True,
    _skip_canonicalize: bool = False,
) -> DCPDedupCompactResult:
    """Compact already-encoded ``int32`` (u32-packed) or ``int64`` physical keys with zero host sync.

    Produces globally sorted ascending ``unique_keys[:unique_count]``
    (``keys_sorted=True``). For ``int32`` inputs, ``u32_wide_pages`` defaults to
    ``False`` (standard 4-bit owner / 19-bit page layout); pass
    ``u32_wide_pages=True`` (or ``None`` for auto-selection) when ``keys`` was
    encoded with the 21-bit wide-page layout.
    """
    if keys.ndim != 1 or keys.dtype not in (torch.int32, torch.int64):
        raise ValueError(
            f"keys must be 1D int32 or int64, got {keys.dtype} {tuple(keys.shape)}"
        )
    n = int(rows) * int(topk)
    if int(keys.shape[0]) != n:
        raise ValueError(f"keys length ({keys.shape[0]}) must equal rows * topk ({n})")
    if isinstance(max_unique, bool) or isinstance(slot_offset, bool):
        raise ValueError("max_unique and slot_offset must be non-negative integers")
    w = int(world_size)
    cap = int(max_unique)
    offset = int(slot_offset)
    if not 1 <= w <= DCP_DEDUP_MAX_WORLD:
        raise ValueError(f"world_size must be in [1, {DCP_DEDUP_MAX_WORLD}]")
    if cap < 0 or offset < 0:
        raise ValueError("max_unique and slot_offset must be non-negative")
    if n > _INT32_MAX or offset + cap > _INT32_MAX:
        raise ValueError(
            f"slot_offset + max_unique ({offset} + {cap}) must fit in int32 scratch indices (<= {_INT32_MAX})"
        )
    use_u32 = keys.dtype == torch.int32
    if use_u32:
        u32_wide, _, _, _, _, _ = resolve_u32_key_layout(
            world_size=w,
            u32_wide_pages=u32_wide_pages,
        )
    else:
        u32_wide = False

    device = keys.device
    scratch_out = _validate_scratch_indices_out(
        scratch_indices_out,
        rows=rows,
        topk=topk,
        device=device,
        inputs=(keys,),
    )
    fill_tail = bool(fill_invalid_tail)

    if device.type != "cuda":
        return _compact_encoded_pytorch(
            keys,
            rows=rows,
            topk=topk,
            world_size=w,
            max_unique=cap,
            slot_offset=offset,
            u32_wide_pages=u32_wide if use_u32 else None,
            scratch_indices_out=scratch_out,
            fill_invalid_tail=fill_tail,
            _skip_canonicalize=bool(_skip_canonicalize),
        )

    with torch.cuda.device(device):
        if n == 0:
            return _compact_encoded_pytorch(
                keys,
                rows=rows,
                topk=topk,
                world_size=w,
                max_unique=cap,
                slot_offset=offset,
                u32_wide_pages=u32_wide if use_u32 else None,
                scratch_indices_out=scratch_out,
                fill_invalid_tail=fill_tail,
                _skip_canonicalize=bool(_skip_canonicalize),
            )

        num_input_blocks = (n + _MULTI_CTA_BLOCK - 1) // _MULTI_CTA_BLOCK
        if n > _SINGLE_CTA_MAX_N and num_input_blocks > _MAX_MULTI_CTA_BLOCKS:
            return _compact_encoded_pytorch(
                keys,
                rows=rows,
                topk=topk,
                world_size=w,
                max_unique=cap,
                slot_offset=offset,
                u32_wide_pages=u32_wide if use_u32 else None,
                scratch_indices_out=scratch_out,
                fill_invalid_tail=fill_tail,
                _skip_canonicalize=bool(_skip_canonicalize),
            )

        # Canonicalize negative keys and out-of-world owners to the invalid sentinel
        # before CUB DeviceRadixSort unless the caller already emitted canonical keys.
        canon_keys = (
            keys.contiguous()
            if _skip_canonicalize
            else _canonicalize_packed_keys(
                keys,
                world_size=w,
                u32_wide_pages=u32_wide if use_u32 else None,
            )
        )
        # CUB DeviceRadixSort: 4 passes on int32 (u32 fast path), 8 passes on int64;
        # zero host sync, CUDA-graph safe.
        sorted_keys, orig_pos = torch.sort(canon_keys, dim=0, stable=False)

        unique_keys = torch.empty((cap,), dtype=torch.int64, device=device)
        unique_count = torch.empty((1,), dtype=torch.int32, device=device)
        total_unique = torch.empty((1,), dtype=torch.int32, device=device)
        rank_offsets = torch.empty((w + 1,), dtype=torch.int32, device=device)
        scratch_flat = (
            scratch_out.view(-1)
            if scratch_out is not None
            else torch.empty((n,), dtype=torch.int32, device=device)
        )
        overflow = torch.empty((1,), dtype=torch.bool, device=device)

        if n <= _SINGLE_CTA_MAX_N:
            block = 512 if n <= 512 else (1024 if n <= 2048 else 2048)
            _compact_single_cta_kernel[(1,)](
                sorted_keys,
                orig_pos,
                unique_keys,
                unique_count,
                total_unique,
                rank_offsets,
                scratch_flat,
                overflow,
                n,
                cap,
                offset,
                WORLD_SIZE=w,
                USE_U32=use_u32,
                U32_WIDE_PAGES=u32_wide,
                FILL_INVALID_TAIL=fill_tail,
                BLOCK=block,
                num_warps=4 if block <= 512 else 8,
            )
        else:
            num_blocks_pad = max(32, triton.next_power_of_2(num_input_blocks))
            block_counts = torch.empty(
                (num_input_blocks,), dtype=torch.int32, device=device
            )
            block_rank_counts = torch.empty(
                (w * num_input_blocks,), dtype=torch.int32, device=device
            )
            _compact_pass1_counts_kernel[(num_input_blocks,)](
                sorted_keys,
                block_counts,
                block_rank_counts,
                n,
                num_input_blocks,
                WORLD_SIZE=w,
                USE_U32=use_u32,
                U32_WIDE_PAGES=u32_wide,
                BLOCK=_MULTI_CTA_BLOCK,
                num_warps=8,
            )
            num_out_blocks = (
                (cap + _MULTI_CTA_BLOCK - 1) // _MULTI_CTA_BLOCK if fill_tail else 0
            )
            grid2 = (max(num_input_blocks, num_out_blocks, 1),)
            _compact_pass2_scatter_kernel[grid2](
                sorted_keys,
                orig_pos,
                block_counts,
                block_rank_counts,
                unique_keys,
                unique_count,
                total_unique,
                rank_offsets,
                scratch_flat,
                overflow,
                n,
                num_input_blocks,
                cap,
                offset,
                WORLD_SIZE=w,
                USE_U32=use_u32,
                U32_WIDE_PAGES=u32_wide,
                FILL_INVALID_TAIL=fill_tail,
                BLOCK=_MULTI_CTA_BLOCK,
                NUM_BLOCKS_PAD=num_blocks_pad,
                num_warps=8,
            )

    return DCPDedupCompactResult(
        unique_keys=unique_keys,
        unique_count=unique_count,
        total_unique=total_unique,
        rank_offsets=rank_offsets,
        scratch_indices=(
            scratch_out if scratch_out is not None else scratch_flat.view(rows, topk)
        ),
        overflow=overflow,
        slot_offset=offset,
        max_unique=cap,
        world_size=w,
        rows=rows,
        topk=topk,
        keys_sorted=True,
        tail_filled=fill_tail,
    )


def compact_dcp_physical_keys_gpu(
    global_indices: torch.Tensor,
    page_table: torch.Tensor,
    *,
    world_size: int,
    group_records: int,
    local_page_records: int,
    request_ids: torch.Tensor | None = None,
    num_pages: int | None = None,
    max_unique: int | None = None,
    slot_offset: int = 0,
    prefer_u32: bool = True,
    u32_wide_pages: bool | None = None,
    scratch_indices_out: torch.Tensor | None = None,
    fill_invalid_tail: bool = True,
    sort_free: bool = False,
) -> DCPDedupCompactResult:
    """Compact physical keys with zero host sync via radix sort or sort-free CuTe hash.

    Because this entry point owns both encoding and compaction, ``u32_wide_pages=None``
    auto-selects the 21-bit wide-page ``int32`` layout for ``world_size <= 4``
    (up to ``2,097,152`` pages) and the 19-bit layout for ``5 <= world_size <= 16``.

    When ``sort_free=False`` (default), returns globally sorted ascending
    ``unique_keys`` (``keys_sorted=True``), which is compatible with both
    ``PCIeDCPKVGather.gather_dedup`` and ``compact_dcp_l20_delta_gpu``. When
    ``sort_free=True`` and inputs fit in the 31-bit hash pipeline, returns
    owner-contiguous first-appearance ``unique_keys`` (``keys_sorted=False``),
    which satisfies ``PCIeDCPKVGather.gather_dedup`` and must not be passed as
    ``base_unique_keys`` to ``compact_dcp_l20_delta_gpu``.
    """
    rows, topk, _, _ = _validate_encode_inputs(
        global_indices,
        page_table,
        world_size=world_size,
        group_records=group_records,
        local_page_records=local_page_records,
        request_ids=request_ids,
        num_pages=num_pages,
    )
    if (max_unique is not None and isinstance(max_unique, bool)) or isinstance(
        slot_offset, bool
    ):
        raise ValueError("max_unique and slot_offset must be non-negative integers")
    n = rows * topk
    cap = n if max_unique is None else int(max_unique)
    offset = int(slot_offset)
    if cap < 0 or offset < 0:
        raise ValueError("max_unique and slot_offset must be non-negative")
    if n > _INT32_MAX or offset + cap > _INT32_MAX:
        raise ValueError(
            f"slot_offset + max_unique ({offset} + {cap}) must fit in int32 scratch indices (<= {_INT32_MAX})"
        )
    scratch_out = _validate_scratch_indices_out(
        scratch_indices_out,
        rows=rows,
        topk=topk,
        device=global_indices.device,
        inputs=(global_indices, page_table, request_ids),
    )

    use_u32 = bool(prefer_u32) and can_use_u32_physical_key(
        world_size=world_size,
        num_pages=num_pages,
        local_page_records=local_page_records,
        u32_wide_pages=u32_wide_pages,
    )
    u32_wide = (
        resolve_u32_key_layout(world_size=world_size, u32_wide_pages=u32_wide_pages)[0]
        if use_u32
        else False
    )

    num_hash_chunks = (n + _HASH_CHUNK_SIZE - 1) // _HASH_CHUNK_SIZE if n > 0 else 0
    if sort_free and use_u32 and n > 0 and num_hash_chunks <= _MAX_HASH_CHUNKS:
        from ._dcp_kv_dedup_hash_cute import compact_dcp_physical_keys_hash_cute

        return compact_dcp_physical_keys_hash_cute(
            global_indices,
            page_table,
            world_size=world_size,
            group_records=group_records,
            local_page_records=local_page_records,
            request_ids=request_ids,
            num_pages=num_pages,
            max_unique=cap,
            slot_offset=offset,
            u32_wide_pages=u32_wide,
            scratch_indices_out=scratch_out,
            fill_invalid_tail=bool(fill_invalid_tail),
        )

    keys = encode_dcp_physical_keys_gpu(
        global_indices,
        page_table,
        world_size=world_size,
        group_records=group_records,
        local_page_records=local_page_records,
        request_ids=request_ids,
        num_pages=num_pages,
        use_u32=use_u32,
        u32_wide_pages=u32_wide if use_u32 else False,
    )
    return compact_encoded_dcp_keys_gpu(
        keys,
        rows=rows,
        topk=topk,
        world_size=world_size,
        max_unique=cap,
        slot_offset=offset,
        u32_wide_pages=u32_wide if use_u32 else False,
        scratch_indices_out=scratch_out,
        fill_invalid_tail=bool(fill_invalid_tail),
        _skip_canonicalize=True,
    )


def _compact_l20_delta_pytorch(
    global_indices: torch.Tensor,
    page_table: torch.Tensor,
    base_unique_keys: torch.Tensor,
    base_count: torch.Tensor,
    carry_valid: torch.Tensor,
    *,
    world_size: int,
    group_records: int,
    local_page_records: int,
    base_offset: int,
    delta_offset: int,
    delta_cap: int,
    fallback_offset: int,
    slot_capacity: int,
    request_ids: torch.Tensor | None,
    num_pages: int | None,
) -> DCPL20DeltaCompactResult:
    rows, topk = (int(v) for v in global_indices.shape)
    device = global_indices.device
    keys = _encode_keys_pytorch(
        global_indices,
        page_table,
        world_size=world_size,
        group_records=group_records,
        local_page_records=local_page_records,
        request_ids=request_ids,
        num_pages=num_pages,
        use_u32=False,
    )
    base_cap = int(base_unique_keys.shape[0])
    base_count_1 = base_count.reshape(1)
    carry_valid_1 = carry_valid.reshape(1)
    is_valid = keys != DCP_DEDUP_INVALID_KEY
    n = rows * topk
    if n == 0:
        pos = torch.empty((0,), dtype=torch.int64, device=device)
        matched = torch.empty((0,), dtype=torch.bool, device=device)
    elif device.type != "cuda":
        base_count_val = max(0, min(int(base_count.reshape(()).item()), base_cap))
        if base_count_val == 0:
            pos = torch.zeros_like(keys, dtype=torch.int64)
            matched = torch.zeros(keys.shape, dtype=torch.bool, device=device)
        else:
            active_base = base_unique_keys[:base_count_val]
            raw_pos = torch.searchsorted(active_base, keys)
            pos = raw_pos.clamp(max=base_count_val - 1)
            matched = (
                carry_valid_1
                & is_valid
                & (raw_pos < base_count_val)
                & (active_base[pos] == keys)
            )
    else:
        safe_base_count = base_count_1.to(torch.int64).clamp(0, base_cap)
        base_idx = torch.arange(base_cap, dtype=torch.int64, device=device)
        invalid_i64 = torch.full(
            (), DCP_DEDUP_INVALID_KEY, dtype=torch.int64, device=device
        )
        sanitized_base = torch.where(
            base_idx < safe_base_count, base_unique_keys, invalid_i64
        )
        raw_pos = torch.searchsorted(sanitized_base, keys)
        pos = raw_pos.clamp(max=max(base_cap - 1, 0))
        matched = (
            carry_valid_1
            & is_valid
            & (raw_pos < safe_base_count)
            & (sanitized_base[pos] == keys)
        )
    miss_mask = is_valid & (~matched)
    miss_keys = torch.where(
        miss_mask, keys, torch.full_like(keys, DCP_DEDUP_INVALID_KEY)
    )
    delta_plan = _compact_encoded_pytorch(
        miss_keys,
        rows=rows,
        topk=topk,
        world_size=world_size,
        max_unique=delta_cap,
        slot_offset=delta_offset,
    )
    fallback_plan = _compact_encoded_pytorch(
        keys,
        rows=rows,
        topk=topk,
        world_size=world_size,
        max_unique=slot_capacity,
        slot_offset=fallback_offset,
    )
    used_carry = carry_valid_1 & (~delta_plan.overflow)
    delta_overflow = carry_valid_1 & delta_plan.overflow

    hit_slots = (int(base_offset) + pos).to(torch.int32).view(rows, topk)
    carry_scratch = torch.where(
        matched.view(rows, topk), hit_slots, delta_plan.scratch_indices
    )
    scratch_indices = torch.where(
        used_carry, carry_scratch, fallback_plan.scratch_indices
    )

    if delta_cap < slot_capacity:
        pad_tail = torch.full(
            (slot_capacity - delta_cap,),
            DCP_DEDUP_INVALID_KEY,
            dtype=torch.int64,
            device=device,
        )
        padded_delta_keys = torch.cat((delta_plan.unique_keys, pad_tail), dim=0)
    else:
        padded_delta_keys = delta_plan.unique_keys[:slot_capacity]

    return DCPL20DeltaCompactResult(
        active_unique_keys=torch.where(
            used_carry, padded_delta_keys, fallback_plan.unique_keys
        ).contiguous(),
        active_rank_offsets=torch.where(
            used_carry, delta_plan.rank_offsets, fallback_plan.rank_offsets
        ).contiguous(),
        active_unique_count=torch.where(
            used_carry, delta_plan.unique_count, fallback_plan.unique_count
        ).contiguous(),
        active_dst_offset=torch.where(
            used_carry,
            torch.full((1,), int(delta_offset), dtype=torch.int32, device=device),
            torch.full((1,), int(fallback_offset), dtype=torch.int32, device=device),
        ).contiguous(),
        scratch_indices=scratch_indices.contiguous(),
        used_carry=used_carry.contiguous(),
        delta_overflow=delta_overflow.contiguous(),
        total_all_unique=fallback_plan.total_unique.contiguous(),
        total_miss_unique=delta_plan.total_unique.contiguous(),
    )


def compact_dcp_l20_delta_gpu(
    global_indices: torch.Tensor,
    page_table: torch.Tensor,
    base_unique_keys: torch.Tensor,
    base_count: torch.Tensor,
    carry_valid: torch.Tensor,
    *,
    world_size: int,
    group_records: int,
    local_page_records: int,
    base_offset: int,
    delta_offset: int,
    delta_cap: int,
    fallback_offset: int,
    slot_capacity: int,
    request_ids: torch.Tensor | None = None,
    num_pages: int | None = None,
    prefer_u32: bool = True,
    u32_wide_pages: bool | None = None,
) -> DCPL20DeltaCompactResult:
    """Single-sort L20 carry delta compaction + Slot-0 overflow fallback with zero host sync.

    ``base_unique_keys[:base_count]`` must be sorted in strictly ascending order
    (``DCPDedupCompactResult.keys_sorted == True``, as produced by sort-based
    compaction) so device binary search locates exact matches in the L20 base.
    """
    rows, topk, _, _ = _validate_encode_inputs(
        global_indices,
        page_table,
        world_size=world_size,
        group_records=group_records,
        local_page_records=local_page_records,
        request_ids=request_ids,
        num_pages=num_pages,
    )
    if any(
        isinstance(v, bool)
        for v in (base_offset, delta_offset, delta_cap, fallback_offset, slot_capacity)
    ):
        raise ValueError("L20 delta offsets and capacities must be integers")
    n = rows * topk
    cap = int(slot_capacity)
    d_cap = int(delta_cap)
    b_off = int(base_offset)
    d_off = int(delta_offset)
    f_off = int(fallback_offset)
    w = int(world_size)
    if n > cap:
        raise ValueError(f"rows * topk ({n}) exceeds slot_capacity ({cap})")
    if d_cap <= 0 or d_cap > cap:
        raise ValueError(f"delta_cap ({d_cap}) must be in (0, {cap}]")
    if b_off < 0 or d_off < 0 or f_off < 0:
        raise ValueError(
            "base_offset, delta_offset, and fallback_offset must be non-negative"
        )
    if base_unique_keys.ndim != 1 or base_unique_keys.dtype != torch.int64:
        raise ValueError("base_unique_keys must be 1D int64")
    base_cap = int(base_unique_keys.shape[0])
    if base_cap <= 0:
        raise ValueError("base_unique_keys must be non-empty")
    if base_count.numel() != 1 or base_count.dtype != torch.int32:
        raise ValueError(
            f"base_count must be a 1-element int32 tensor, got {base_count.dtype} {tuple(base_count.shape)}"
        )
    if carry_valid.numel() != 1 or carry_valid.dtype != torch.bool:
        raise ValueError(
            f"carry_valid must be a 1-element bool tensor, got {carry_valid.dtype} {tuple(carry_valid.shape)}"
        )
    if (
        n > _INT32_MAX
        or b_off + base_cap > _INT32_MAX
        or d_off + d_cap > _INT32_MAX
        or f_off + cap > _INT32_MAX
    ):
        raise ValueError(
            f"L20 delta scratch-index ranges must fit in int32 (<= {_INT32_MAX})"
        )
    if (
        base_cap > 0
        and d_cap > 0
        and b_off < d_off + d_cap
        and d_off < b_off + base_cap
    ):
        raise ValueError(
            f"L20 base slot range [{b_off}, {b_off + base_cap}) overlaps "
            f"delta slot range [{d_off}, {d_off + d_cap})"
        )
    device = global_indices.device
    if (
        base_unique_keys.device != device
        or base_count.device != device
        or carry_valid.device != device
    ):
        raise ValueError("L20 carry base tensors must be on global_indices device")

    num_input_blocks = (n + _MULTI_CTA_BLOCK - 1) // _MULTI_CTA_BLOCK if n > 0 else 0
    if device.type != "cuda":
        return _compact_l20_delta_pytorch(
            global_indices,
            page_table,
            base_unique_keys,
            base_count,
            carry_valid,
            world_size=w,
            group_records=group_records,
            local_page_records=local_page_records,
            base_offset=b_off,
            delta_offset=d_off,
            delta_cap=d_cap,
            fallback_offset=f_off,
            slot_capacity=cap,
            request_ids=request_ids,
            num_pages=num_pages,
        )

    with torch.cuda.device(device):
        if n == 0 or num_input_blocks > _MAX_MULTI_CTA_BLOCKS:
            return _compact_l20_delta_pytorch(
                global_indices,
                page_table,
                base_unique_keys,
                base_count,
                carry_valid,
                world_size=w,
                group_records=group_records,
                local_page_records=local_page_records,
                base_offset=b_off,
                delta_offset=d_off,
                delta_cap=d_cap,
                fallback_offset=f_off,
                slot_capacity=cap,
                request_ids=request_ids,
                num_pages=num_pages,
            )

        use_u32 = bool(prefer_u32) and can_use_u32_physical_key(
            world_size=w,
            num_pages=num_pages,
            local_page_records=local_page_records,
            u32_wide_pages=u32_wide_pages,
        )
        u32_wide = (
            resolve_u32_key_layout(world_size=w, u32_wide_pages=u32_wide_pages)[0]
            if use_u32
            else False
        )
        keys = encode_dcp_physical_keys_gpu(
            global_indices,
            page_table,
            world_size=w,
            group_records=group_records,
            local_page_records=local_page_records,
            request_ids=request_ids,
            num_pages=num_pages,
            use_u32=use_u32,
            u32_wide_pages=u32_wide if use_u32 else False,
        )
        sorted_keys, orig_pos = torch.sort(keys, dim=0, stable=False)

        base_keys_c = base_unique_keys.contiguous()
        base_count_c = base_count.contiguous()
        carry_valid_c = carry_valid.contiguous()

        block = 512 if n <= 2048 else _MULTI_CTA_BLOCK
        num_blocks = (n + block - 1) // block
        num_blocks_pad = max(32, triton.next_power_of_2(num_blocks))
        search_steps = max(1, base_cap.bit_length())

        block_counts_all = torch.empty((num_blocks,), dtype=torch.int32, device=device)
        block_counts_miss = torch.empty((num_blocks,), dtype=torch.int32, device=device)
        block_rank_all = torch.empty(
            (w * num_blocks,), dtype=torch.int32, device=device
        )
        block_rank_miss = torch.empty(
            (w * num_blocks,), dtype=torch.int32, device=device
        )

        _compact_l20_delta_pass1_kernel[(num_blocks,)](
            sorted_keys,
            base_keys_c,
            base_count_c,
            carry_valid_c,
            block_counts_all,
            block_counts_miss,
            block_rank_all,
            block_rank_miss,
            n,
            num_blocks,
            base_cap,
            WORLD_SIZE=w,
            USE_U32=use_u32,
            U32_WIDE_PAGES=u32_wide,
            SEARCH_STEPS=search_steps,
            BLOCK=block,
            num_warps=4 if block <= 512 else 8,
        )

        active_unique_keys = torch.empty((cap,), dtype=torch.int64, device=device)
        active_rank_offsets = torch.empty((w + 1,), dtype=torch.int32, device=device)
        active_unique_count = torch.empty((1,), dtype=torch.int32, device=device)
        active_dst_offset = torch.empty((1,), dtype=torch.int32, device=device)
        scratch_flat = torch.empty((n,), dtype=torch.int32, device=device)
        used_carry = torch.empty((1,), dtype=torch.bool, device=device)
        delta_overflow = torch.empty((1,), dtype=torch.bool, device=device)
        total_all_unique = torch.empty((1,), dtype=torch.int32, device=device)
        total_miss_unique = torch.empty((1,), dtype=torch.int32, device=device)

        num_out_blocks = (cap + block - 1) // block
        grid2 = (max(num_blocks, num_out_blocks, 1),)
        _compact_l20_delta_pass2_kernel[grid2](
            sorted_keys,
            orig_pos,
            base_keys_c,
            base_count_c,
            carry_valid_c,
            block_counts_all,
            block_counts_miss,
            block_rank_all,
            block_rank_miss,
            active_unique_keys,
            active_rank_offsets,
            active_unique_count,
            active_dst_offset,
            scratch_flat,
            used_carry,
            delta_overflow,
            total_all_unique,
            total_miss_unique,
            n,
            num_blocks,
            base_cap,
            b_off,
            d_off,
            d_cap,
            f_off,
            cap,
            WORLD_SIZE=w,
            USE_U32=use_u32,
            U32_WIDE_PAGES=u32_wide,
            SEARCH_STEPS=search_steps,
            BLOCK=block,
            NUM_BLOCKS_PAD=num_blocks_pad,
            num_warps=4 if block <= 512 else 8,
        )

    return DCPL20DeltaCompactResult(
        active_unique_keys=active_unique_keys,
        active_rank_offsets=active_rank_offsets,
        active_unique_count=active_unique_count,
        active_dst_offset=active_dst_offset,
        scratch_indices=scratch_flat.view(rows, topk),
        used_carry=used_carry,
        delta_overflow=delta_overflow,
        total_all_unique=total_all_unique,
        total_miss_unique=total_miss_unique,
    )


def warmup_dcp_dedup_compact_triton(
    device: torch.device | str,
    *,
    rows: int,
    topk: int = 512,
    world_size: int = 3,
    group_records: int = 16,
    local_page_records: int = 128,
    num_pages: int = 64,
    has_request_ids: bool = True,
    max_unique: int | None = None,
    l20_base_cap: int | None = None,
    l20_delta_cap: int | None = None,
    prefer_u32: bool = True,
    u32_wide_pages: bool | None = None,
    fill_invalid_tail: bool = True,
    sort_free: bool = False,
    indices_dtype: torch.dtype = torch.int32,
    page_table_dtype: torch.dtype = torch.int32,
    request_ids_dtype: torch.dtype = torch.int32,
) -> None:
    """Eagerly compile DCP compaction kernels on CUDA before CUDA graph capture."""
    if isinstance(rows, bool) or not isinstance(rows, int) or rows <= 0:
        raise ValueError(f"rows must be a positive integer, got {rows!r}")
    for arg_name, arg_dtype in (
        ("indices_dtype", indices_dtype),
        ("page_table_dtype", page_table_dtype),
        ("request_ids_dtype", request_ids_dtype),
    ):
        if arg_dtype not in (torch.int32, torch.int64):
            raise ValueError(
                f"{arg_name} must be torch.int32 or torch.int64, got {arg_dtype!r}"
            )
    dev = torch.device(device)
    if dev.type != "cuda":
        return
    r = int(rows)
    k = int(topk)
    with torch.cuda.device(dev):
        if (
            sort_free
            and bool(prefer_u32)
            and can_use_u32_physical_key(
                world_size=world_size,
                num_pages=num_pages,
                local_page_records=local_page_records,
                u32_wide_pages=u32_wide_pages,
            )
        ):
            from ._dcp_kv_dedup_hash_cute import warmup_dcp_dedup_hash_cute

            warmup_dcp_dedup_hash_cute(
                dev,
                world_size=world_size,
                has_request_ids=has_request_ids,
                shared_pt_row=None,
                u32_wide_pages=u32_wide_pages,
                fill_invalid_tail=fill_invalid_tail,
                indices_dtype=indices_dtype,
                page_table_dtype=page_table_dtype,
                request_ids_dtype=request_ids_dtype,
            )
        gi = torch.zeros((r, k), dtype=indices_dtype, device=dev)
        pt = torch.zeros((r, 1), dtype=page_table_dtype, device=dev)
        req = (
            torch.zeros((r,), dtype=request_ids_dtype, device=dev)
            if has_request_ids
            else None
        )
        cap = r * k if max_unique is None else int(max_unique)
        compact_dcp_physical_keys_gpu(
            gi,
            pt,
            world_size=world_size,
            group_records=group_records,
            local_page_records=local_page_records,
            request_ids=req,
            num_pages=num_pages,
            max_unique=cap,
            prefer_u32=prefer_u32,
            u32_wide_pages=u32_wide_pages,
            fill_invalid_tail=fill_invalid_tail,
            sort_free=sort_free,
        )
        if not has_request_ids and r > 1:
            pt_shared = torch.zeros((1, 1), dtype=page_table_dtype, device=dev)
            compact_dcp_physical_keys_gpu(
                gi,
                pt_shared,
                world_size=world_size,
                group_records=group_records,
                local_page_records=local_page_records,
                request_ids=None,
                num_pages=num_pages,
                max_unique=cap,
                prefer_u32=prefer_u32,
                u32_wide_pages=u32_wide_pages,
                fill_invalid_tail=fill_invalid_tail,
                sort_free=sort_free,
            )
        if l20_base_cap is not None and l20_delta_cap is not None:
            l20_slot_cap = max(r * k, cap, int(l20_delta_cap))
            base_keys = torch.full(
                (int(l20_base_cap),),
                DCP_DEDUP_INVALID_KEY,
                dtype=torch.int64,
                device=dev,
            )
            base_cnt = torch.zeros((1,), dtype=torch.int32, device=dev)
            carry_v = torch.ones((1,), dtype=torch.bool, device=dev)
            compact_dcp_l20_delta_gpu(
                gi,
                pt,
                base_keys,
                base_cnt,
                carry_v,
                world_size=world_size,
                group_records=group_records,
                local_page_records=local_page_records,
                base_offset=l20_slot_cap,
                delta_offset=l20_slot_cap + int(l20_base_cap),
                delta_cap=int(l20_delta_cap),
                fallback_offset=0,
                slot_capacity=l20_slot_cap,
                request_ids=req,
                num_pages=num_pages,
                prefer_u32=prefer_u32,
                u32_wide_pages=u32_wide_pages,
            )


__all__ = [
    "DCPDedupCompactResult",
    "DCPL20DeltaCompactResult",
    "DCP_DEDUP_INVALID_KEY",
    "DCP_DEDUP_MAX_WORLD",
    "DCP_DEDUP_OFF_BITS",
    "DCP_DEDUP_OFF_MASK",
    "DCP_DEDUP_OOB_BIT",
    "DCP_DEDUP_OWNER_SHIFT",
    "DCP_DEDUP_PAGE_BITS",
    "DCP_DEDUP_PAGE_MASK",
    "DCP_DEDUP_U32_INVALID_KEY",
    "DCP_DEDUP_U32_MAX_OFF",
    "DCP_DEDUP_U32_MAX_PAGES",
    "DCP_DEDUP_U32_MAX_WORLD",
    "DCP_DEDUP_U32_OFF_BITS",
    "DCP_DEDUP_U32_OOB_BIT",
    "DCP_DEDUP_U32_OWNER_SHIFT",
    "DCP_DEDUP_U32_PAGE_BITS",
    "DCP_DEDUP_U32_WIDE_MAX_PAGES",
    "DCP_DEDUP_U32_WIDE_MAX_WORLD",
    "DCP_DEDUP_U32_WIDE_OOB_BIT",
    "DCP_DEDUP_U32_WIDE_OWNER_SHIFT",
    "DCP_DEDUP_U32_WIDE_PAGE_BITS",
    "can_use_u32_physical_key",
    "compact_dcp_l20_delta_gpu",
    "compact_dcp_physical_keys_gpu",
    "compact_encoded_dcp_keys_gpu",
    "encode_dcp_physical_keys_gpu",
    "resolve_u32_key_layout",
    "u32_max_pages_for_world_size",
    "warmup_dcp_dedup_compact_triton",
]
