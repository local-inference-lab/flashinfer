"""Host-only unit tests for GPU CSF preparation Triton helpers."""

from __future__ import annotations

import os
import subprocess
import sys


def test_csf_prepare_column_padded_read_and_pack_match_pad_csf_blocks() -> None:
    """Verify _read, _pack_codes, and _pack_records follow the pad_csf_blocks contract.

    Live rows keep their row palette base with zero offset and zero added exceptions on
    padded columns (including C0 + C > SC, EXCEPTIONS=True, LEGACY=True/False, LUT=True/False,
    and MXFP4 BITS=1 / PAD=0), while appended rows use PAD.
    """
    code = r"""
import numpy as np
import torch
import triton
import triton.language as tl
from b12x._lib.quant._csf_prepare import _pack_codes, _pack_records, _read
from b12x.loader._csf_blocks import (
    export_csf_blocks,
    logical_csf_components,
    pad_csf_blocks,
    slice_csf_blocks,
    transform_csf_blocks,
)


def _decode_plane(plane):
    bases, fields, pos, vals = logical_csf_components(plane)
    out = bases[:, None] + fields
    out.ravel()[pos] = vals
    return out


def _make_legacy_slab(plane):
    bits = 4 if plane.quantization == "nvfp4" else 1
    fields_per_byte = 8 // bits
    bases, offsets, positions, values = logical_csf_components(plane)
    codes = np.bitwise_or.reduce(
        offsets.reshape(plane.rows, -1, fields_per_byte)
        << (np.arange(fields_per_byte) * bits),
        axis=-1,
    ).astype(np.uint8)
    fixed = np.concatenate(
        (bases.reshape(-1, 16), codes.reshape(plane.rows // 16, -1)), axis=1
    ).reshape(-1)
    words = (positions.astype(np.uint32) | (values.astype(np.uint32) << 24)).astype(
        np.int32
    )
    starts = torch.tensor([0, len(words)], dtype=torch.int32)
    return torch.from_numpy(fixed.copy()), torch.from_numpy(words.copy()), starts


@triton.jit
def _probe_read(
    P0,
    P1,
    P2,
    P3,
    P4,
    Starts,
    out_base,
    out_code,
    out_val,
    out_found,
    SR: tl.constexpr,
    SC: tl.constexpr,
    BITS: tl.constexpr,
    LEGACY: tl.constexpr,
    R0: tl.constexpr,
    R1: tl.constexpr,
    C0: tl.constexpr,
    C1: tl.constexpr,
    LR: tl.constexpr,
    PAD: tl.constexpr,
    EXCEPTIONS: tl.constexpr,
    ROW_IDX: tl.constexpr,
):
    col = tl.arange(0, 16)
    valid = col < 16
    b, c, v, f = _read(
        P0,
        P1,
        P2,
        P3,
        P4,
        Starts,
        0,
        tl.full((16,), ROW_IDX, dtype=tl.int32),
        col,
        valid,
        SR=SR,
        SC=SC,
        BITS=BITS,
        LEGACY=LEGACY,
        R0=R0,
        R1=R1,
        C0=C0,
        C1=C1,
        LR=LR,
        JOIN=1,
        ROT=0,
        PAD=PAD,
        EXCEPTIONS=EXCEPTIONS,
    )
    tl.store(out_base + col, b)
    tl.store(out_code + col, c)
    tl.store(out_val + col, v)
    tl.store(out_found + col, f.to(tl.int32))


for quantization, bits, pad_val in (("nvfp4", 4, 127), ("mxfp4", 1, 0)):
    sr, sc = 128, 16
    rng = np.random.default_rng(1234 + bits)
    bases_arr = rng.integers(20, 200, size=sr, dtype=np.uint8)
    bases_arr[0] = 100
    offsets_arr = rng.integers(0, 1 << bits, size=(sr, sc), dtype=np.uint8)
    # Build source with real live-cell exceptions on row 0, cols 4 and 11.
    exc_pos = np.array([0 * sc + 4, 0 * sc + 11], dtype=np.uint32)
    exc_val = np.array([230, 5], dtype=np.uint8)
    fields_per_byte = 8 // bits
    packed_codes = np.bitwise_or.reduce(
        offsets_arr.reshape(sr, -1, fields_per_byte)
        << (np.arange(fields_per_byte) * bits),
        axis=-1,
    ).astype(np.uint8)
    fixed = np.concatenate(
        (bases_arr.reshape(-1, 16), packed_codes.reshape(sr // 16, -1)), axis=1
    )
    exc_words = exc_pos | (exc_val.astype(np.uint32) << 24)
    plane = export_csf_blocks(
        fixed, exc_words, rows=sr, columns=sc, quantization=quantization
    )
    # Slice [0:96, 4:12] and pad to 128 rows x 16 columns (so C0 + C = 20 > SC = 16).
    r0, r1, c0, c1, lr, lc = 0, 96, 4, 12, 128, 16
    ref_padded = pad_csf_blocks(
        slice_csf_blocks(plane, row_range=(r0, r1), column_range=(c0, c1)),
        rows=lr,
        columns=lc,
        row_base=pad_val,
    )
    ref_dense = _decode_plane(ref_padded)

    p0_leg, p4_leg, starts_leg = _make_legacy_slab(plane)
    p0_v1 = torch.from_numpy(plane.bases.copy())
    p1_v1 = torch.from_numpy(plane.codes.copy())
    p2_v1 = torch.from_numpy(plane.page_bases.copy())
    p3_v1 = torch.from_numpy(plane.offsets.copy())
    p4_v1 = torch.from_numpy(plane.exceptions.copy())
    starts_v1 = torch.tensor([0, len(plane.exceptions)], dtype=torch.int32)
    dummy = torch.zeros(16, dtype=torch.int32)

    for legacy in (True, False):
        if legacy:
            args = (p0_leg, dummy, dummy, dummy, p4_leg, starts_leg)
        else:
            args = (p0_v1, p1_v1, p2_v1, p3_v1, p4_v1, starts_v1)

        # Live row 0: live cols [0..7] have exact values (including source exceptions at col 0 and col 7);
        # padded cols [8..15] (extending past SC) decode to row_base=100, code=0, found=0.
        ob, oc, ov, of = [torch.zeros(16, dtype=torch.int32) for _ in range(4)]
        _probe_read[(1,)](
            *args,
            ob,
            oc,
            ov,
            of,
            SR=sr,
            SC=sc,
            BITS=bits,
            LEGACY=legacy,
            R0=r0,
            R1=r1,
            C0=c0,
            C1=c1,
            LR=lr,
            PAD=pad_val,
            EXCEPTIONS=True,
            ROW_IDX=0,
        )
        assert ov.tolist() == ref_dense[0].tolist(), (legacy, quantization, ov.tolist(), ref_dense[0].tolist())
        assert ob[8:].tolist() == [100] * 8
        assert oc[8:].tolist() == [0] * 8
        assert of[0].item() == 1 and of[7].item() == 1
        assert of[8:].tolist() == [0] * 8

        # Appended row 100 (>= R1): all cols decode to PAD with code=0, found=0.
        ob2, oc2, ov2, of2 = [torch.zeros(16, dtype=torch.int32) for _ in range(4)]
        _probe_read[(1,)](
            *args,
            ob2,
            oc2,
            ov2,
            of2,
            SR=sr,
            SC=sc,
            BITS=bits,
            LEGACY=legacy,
            R0=r0,
            R1=r1,
            C0=c0,
            C1=c1,
            LR=lr,
            PAD=pad_val,
            EXCEPTIONS=True,
            ROW_IDX=100,
        )
        assert ob2.tolist() == [pad_val] * 16
        assert oc2.tolist() == [0] * 16
        assert ov2.tolist() == [pad_val] * 16
        assert of2.tolist() == [0] * 16

        # Exercise _pack_codes + _pack_records (WRITE=False and WRITE=True) for both LUT=False and LUT=True.
        # Construct table where Table[100] = 255 (> 256 - (1 << bits)) and Table[pad_val] = 17.
        table_np = ((np.arange(256, dtype=np.uint16) * 5 + 17) % 256).astype(np.uint8)
        table_np[100] = 255
        table_np[pad_val] = 17
        table_t = torch.from_numpy(table_np.copy())

        for use_lut in (False, True):
            expected_plane = (
                transform_csf_blocks(ref_padded, table_np) if use_lut else ref_padded
            )
            expected_dense = _decode_plane(expected_plane)
            cg = (lc + 3) // 4
            groups = ((lr + 127) // 128) * cg
            pages = (groups + 31) // 32
            counts = torch.zeros(groups, dtype=torch.int32)
            dst_dummy = torch.zeros(16, dtype=torch.uint8)
            prefix_dummy = torch.zeros(groups + 1, dtype=torch.int64)
            _pack_records[(groups, 1)](
                *args,
                table_t,
                counts,
                prefix_dummy,
                dst_dummy,
                SR=sr,
                SC=sc,
                BITS=bits,
                LEGACY=legacy,
                R0=r0,
                R1=r1,
                C0=c0,
                C1=c1,
                LR=lr,
                JOIN=1,
                ROT=0,
                PAD=pad_val,
                R=lr,
                C=lc,
                SECTIONS=1,
                DEST=2,
                LUT=use_lut,
                WRITE=False,
                RECORDS=0,
                VALUES=0,
                PAGES=0,
                OFFSETS=0,
            )
            # Trailing padded column groups (groups 2 and 3 cover cols 8..15) emit ZERO exceptions.
            assert counts[2].item() == 0 and counts[3].item() == 0, (
                legacy,
                quantization,
                use_lut,
                counts.tolist(),
            )
            total_exc = int(counts.sum().item())
            prefix = torch.zeros(groups + 1, dtype=torch.int64)
            torch.cumsum(counts, 0, out=prefix[1:])

            bases_off = 0
            codes_off = lr
            codes_bytes = lr * lc * bits // 8
            records_off = (codes_off + codes_bytes + 3) // 4 * 4
            values_off = records_off + total_exc * 2
            pages_off = (values_off + total_exc + 3) // 4 * 4
            offsets_off = pages_off + pages * 4
            total_bytes = offsets_off + (groups + pages) * 2
            dst = torch.zeros(total_bytes, dtype=torch.uint8)

            _pack_codes[(groups, 1)](
                *args,
                table_t,
                dst,
                SR=sr,
                SC=sc,
                BITS=bits,
                LEGACY=legacy,
                R0=r0,
                R1=r1,
                C0=c0,
                C1=c1,
                LR=lr,
                JOIN=1,
                ROT=0,
                PAD=pad_val,
                R=lr,
                C=lc,
                SECTIONS=1,
                DEST=2,
                LUT=use_lut,
                BASES=bases_off,
                CODES=codes_off,
            )
            _pack_records[(groups, 1)](
                *args,
                table_t,
                counts,
                prefix,
                dst,
                SR=sr,
                SC=sc,
                BITS=bits,
                LEGACY=legacy,
                R0=r0,
                R1=r1,
                C0=c0,
                C1=c1,
                LR=lr,
                JOIN=1,
                ROT=0,
                PAD=pad_val,
                R=lr,
                C=lc,
                SECTIONS=1,
                DEST=2,
                LUT=use_lut,
                WRITE=True,
                RECORDS=records_off,
                VALUES=values_off,
                PAGES=pages_off,
                OFFSETS=offsets_off,
            )
            # Verify serialized page offsets (including terminal page end offset == total_exc).
            serialized_offsets = np.frombuffer(
                dst[offsets_off : offsets_off + (groups + pages) * 2].numpy().tobytes(),
                dtype=np.uint16,
            )
            assert int(serialized_offsets[-1]) == total_exc, (
                legacy,
                quantization,
                use_lut,
                serialized_offsets.tolist(),
                total_exc,
            )
            for g in range(groups):
                assert int(serialized_offsets[g + g // 32]) == int(
                    prefix[g].item() - prefix[(g // 32) * 32].item()
                )
            # Reconstruct DEST=2 output directly and verify 0-ULP agreement with expected_dense.
            bases_out = dst[bases_off : bases_off + lr].numpy().astype(np.int32)
            codes_raw = dst[codes_off : codes_off + codes_bytes].numpy()
            recon = np.zeros((lr, lc), dtype=np.int32)
            for g in range(groups):
                cc = g * 4
                nc = min(4, lc - cc)
                g_bytes = codes_raw[
                    (cc * lr * bits // 8) : ((cc + nc) * lr * bits // 8)
                ]
                unpacked = np.empty(lr * nc, dtype=np.int32)
                for k in range(fields_per_byte):
                    unpacked[k::fields_per_byte] = (g_bytes >> (k * bits)) & (
                        (1 << bits) - 1
                    )
                unpacked = unpacked.reshape(lr, nc)
                recon[:, cc : cc + nc] = bases_out[:, None] + unpacked
                first = int(prefix[g].item())
                cnt = int(counts[g].item())
                if cnt > 0:
                    rec_pos = np.frombuffer(
                        dst[records_off + first * 2 : records_off + (first + cnt) * 2].numpy().tobytes(),
                        dtype=np.uint16,
                    )
                    rec_val = dst[values_off + first : values_off + first + cnt].numpy()
                    for pos_entry, val_entry in zip(rec_pos, rec_val):
                        rr_i, cc_i = int(pos_entry) // 4, int(pos_entry) % 4
                        recon[rr_i, cc + cc_i] = int(val_entry)
            np.testing.assert_array_equal(recon.astype(np.uint8), expected_dense)
"""
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["TRITON_INTERPRET"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
