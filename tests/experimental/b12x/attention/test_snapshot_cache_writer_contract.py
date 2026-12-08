"""Host validation for immutable history snapshots and prepared writer identities."""

from dataclasses import replace

import pytest
import torch

from b12x.attention.compressed_sparse_mla.cache_writer import (
    CacheWriterQuery,
    TUNING,
    _validate_query,
)
from b12x.attention._shared.mla import kv_cache as writer


def snapshot_query(**changes):
    return replace(
        CacheWriterQuery(
            max_rows=8,
            page_size=136,
            cache_kind="swa",
            snapshot_tokens=128,
            max_requests=1,
        ),
        **changes,
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"snapshot_tokens": 64},
        {"max_requests": 0},
        {"page_size": 128},
        {"cache_format": "deepseek_v4"},
        {"cache_kind": "indexed"},
        {"snapshot_tokens": 0},
        {"snapshot_tokens": True},
        {"max_requests": 2**31},
    ],
)
def test_snapshot_query_rejects_incompatible_contracts(changes):
    with pytest.raises((TypeError, ValueError)):
        _validate_query(snapshot_query(**changes), None)


def test_snapshot_query_records_geometry_and_preserves_plain_writer_defaults():
    plain = CacheWriterQuery(max_rows=8, page_size=136, cache_kind="swa")
    snapshot = snapshot_query()
    for query in (plain, snapshot):
        _validate_query(query, None)
        encoded = TUNING.encode_query(query)
        assert set(encoded) == TUNING.query_fields
    assert TUNING.encode_query(plain) != TUNING.encode_query(snapshot)
    assert (plain.snapshot_tokens, plain.max_requests) == (0, 0)
    assert TUNING.query_schema_version == 24


def operands():
    history = torch.zeros((5, 128 * 528 + 256), dtype=torch.uint8)[:, : 128 * 528]
    cache = torch.empty((2, 136 * 528 + 32), dtype=torch.uint8)[:, : 136 * 528]
    rows = torch.tensor([4, 0], dtype=torch.int64)
    kv = torch.empty((8, 512), dtype=torch.bfloat16)
    slots = torch.empty(8, dtype=torch.int64)
    return history, rows, kv, cache, slots


def test_snapshot_layout_accepts_padded_source_and_destination_rows():
    args = operands()
    writer._validate_cache_snapshot(*args, snapshot_tokens=128, max_requests=2)


@pytest.mark.parametrize(
    "defect", ["rows_dtype", "rows_stride", "page_count", "history_width", "alias"]
)
def test_snapshot_layout_rejects_unsupported_views_and_read_write_aliases(defect):
    history, rows, kv, cache, slots = operands()
    if defect == "rows_dtype":
        rows = rows.int()
    elif defect == "rows_stride":
        rows = torch.zeros(4, dtype=torch.int64)[::2]
    elif defect == "page_count":
        cache = cache[:1]
    elif defect == "history_width":
        history = history[:, :-1]
    else:
        history = cache[:, : 128 * 528]
    with pytest.raises(ValueError):
        writer._validate_cache_snapshot(
            history, rows, kv, cache, slots, snapshot_tokens=128, max_requests=2
        )


def test_snapshot_program_identity_ignores_layer_offsets_and_runtime_row_strides(
    monkeypatch,
):
    # Only construct program facts; CUDA tensor bindings and compilation are not exercised.
    monkeypatch.setattr(writer, "_snapshot_cache_writer_args", lambda *args: ())
    history, rows, kv, cache, slots = operands()
    first = writer._snapshot_cache_writer_launch(
        kv, cache, slots, history, rows, 136, 128
    )[2]
    backing = torch.empty((9, 128 * 528 + 512), dtype=torch.uint8)
    shifted = backing[:, 256 : 256 + 128 * 528]
    wider_cache = torch.empty((2, 136 * 528 + 64), dtype=torch.uint8)[:, : 136 * 528]
    strided_kv = torch.empty((8, 520), dtype=torch.bfloat16)[:, :512]
    second = writer._snapshot_cache_writer_launch(
        strided_kv, wider_cache, slots, shifted, rows, 136, 128
    )[2]
    assert first.hash_key == second.hash_key
    changed = writer._snapshot_cache_writer_launch(
        kv, cache, slots, history, rows, 135, 128
    )[2]
    assert first.hash_key != changed.hash_key


def test_kv_cache_writers_gate_pdl_and_include_use_pdl_in_compile_specs(monkeypatch):
    """KV-cache writers respect B12X_SM120_CONSUMER_PDL and isolate use_pdl in specs/caches."""
    from b12x._lib.program_cache import PreparationProgramCache
    from b12x.attention.compressed_sparse_mla import cache_writer as csm_cw
    from b12x.attention.sparse_mla import _preparation as sm_prep

    monkeypatch.setattr(writer, "_snapshot_cache_writer_args", lambda *args: ())
    monkeypatch.setattr(writer, "_compressed_cache_writer_args", lambda *args: ())
    monkeypatch.setattr(writer, "_to_kernel_tensor", lambda *args, **kwargs: None)
    monkeypatch.setattr(writer, "current_cuda_stream", lambda: None)

    history, rows, kv, cache, slots = operands()

    # Explicit use_pdl=True vs False produces distinct KernelCompileSpec hash keys.
    snap_off = writer._snapshot_cache_writer_launch(
        kv, cache, slots, history, rows, 136, 128, use_pdl=False
    )
    snap_on = writer._snapshot_cache_writer_launch(
        kv, cache, slots, history, rows, 136, 128, use_pdl=True
    )
    assert snap_off[0].use_pdl is False
    assert snap_on[0].use_pdl is True
    assert snap_off[2].hash_key != snap_on[2].hash_key

    comp_off = writer._compressed_cache_writer_launch(
        kv, cache, slots, 136, "swa", "deepseek_v41", use_pdl=False
    )
    comp_on = writer._compressed_cache_writer_launch(
        kv, cache, slots, 136, "swa", "deepseek_v41", use_pdl=True
    )
    assert comp_off[0].use_pdl is False
    assert comp_on[0].use_pdl is True
    assert comp_off[2].hash_key != comp_on[2].hash_key

    glm_cache = torch.empty((2, 64, 528), dtype=torch.uint8)
    glm_off = writer._glm_next_cache_writer_launch(kv, glm_cache, slots, use_pdl=False)
    glm_on = writer._glm_next_cache_writer_launch(kv, glm_cache, slots, use_pdl=True)
    assert glm_off[0].use_pdl is False
    assert glm_on[0].use_pdl is True
    assert glm_off[2].version == 2
    assert glm_off[2].hash_key != glm_on[2].hash_key

    # Pre-SM120 and B12X_SM120_CONSUMER_PDL=0 disable PDL; SM120 defaults ON.
    monkeypatch.delenv("B12X_SM120_CONSUMER_PDL", raising=False)
    monkeypatch.setattr("b12x._lib.utils.pdl.get_sm_version", lambda _dev: 90)
    assert writer._kv_cache_pdl_enabled(0) is False
    monkeypatch.setattr("b12x._lib.utils.pdl.get_sm_version", lambda _dev: 120)
    assert writer._kv_cache_pdl_enabled(0) is True
    monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "0")
    assert writer._kv_cache_pdl_enabled(0) is False

    # Outer preparation caches isolate B12X_SM120_CONSUMER_PDL toggles.
    for factory, args in (
        (csm_cw.compile_cache_writer, ({"q": 1}, 0)),
        (sm_prep.compile_cache_writer, ({"q": 1}, 0)),
    ):
        calls: list[object] = []
        with monkeypatch.context() as mp:
            mp.setattr(
                factory,
                "_function",
                lambda *_a, _c=calls: (_c.append(object()) or _c[-1]),
            )
            with PreparationProgramCache().activate():
                mp.setenv("B12X_SM120_CONSUMER_PDL", "0")
                e_off = factory(*args)
                mp.setenv("B12X_SM120_CONSUMER_PDL", "1")
                e_on = factory(*args)
                assert e_off is not e_on
                assert len(calls) == 2
