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


def test_snapshot_append_waits_on_pdl_before_global_stores():
    import inspect

    src = inspect.getsource(writer.SnapshotAndCacheDsv41SwaKernel.snapshot_append)
    wait_pos = src.find("griddepcontrol_wait()")
    copy_branch_pos = src.find("if task < copies:")
    first_store_pos = src.find("st_global_v4_u32")
    assert wait_pos != -1, "snapshot_append must guard PDL with griddepcontrol_wait()"
    assert copy_branch_pos != -1 and first_store_pos != -1
    assert wait_pos < copy_branch_pos < first_store_pos, (
        "griddepcontrol_wait() must precede the history-copy branch and all global stores "
        "so destination cache aliasing a preceding PDL producer's dead workspace cannot race"
    )


def test_cache_writer_pdl_gating_and_compile_spec_keys(monkeypatch):
    from b12x._lib.utils import pdl as pdl_mod
    from b12x.attention.compressed_sparse_mla import cache_writer as cw_mod

    monkeypatch.setattr(writer, "_snapshot_cache_writer_args", lambda *args: ())
    monkeypatch.setattr(writer, "_compressed_cache_writer_args", lambda *args: ())
    monkeypatch.setattr(writer, "_to_kernel_tensor", lambda *args, **kwargs: None)
    monkeypatch.setattr(writer, "current_cuda_stream", lambda: None)

    # Default constructors do not hardcode use_pdl=True.
    assert writer.ConcatAndCacheGlmNextMlaKernel(64).use_pdl is False
    assert writer.SnapshotAndCacheDsv41SwaKernel(136, 128).use_pdl is False

    # CPU tensors always resolve use_pdl=False.
    history, rows, kv, cache, slots = operands()
    k_snap_cpu, _, spec_snap_cpu = writer._snapshot_cache_writer_launch(
        kv, cache, slots, history, rows, 136, 128
    )
    assert k_snap_cpu.use_pdl is False
    assert spec_snap_cpu.version == 6

    # Mock SM120 device capability so we can test PDL ON vs OFF on CPU CI.
    monkeypatch.setattr(pdl_mod, "get_sm_version", lambda _dev: 120)
    monkeypatch.setattr(
        writer,
        "_cache_writer_pdl_enabled",
        lambda _dev: pdl_mod.sm120_consumer_pdl_enabled(
            "cuda:0", env_var="B12X_MLA_CACHE_WRITER_PDL", default=True
        ),
    )

    # 1. Snapshot writer: PDL toggle flips kernel.use_pdl and KernelCompileSpec hash_key.
    monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "1")
    monkeypatch.delenv("B12X_MLA_CACHE_WRITER_PDL", raising=False)
    k_snap_on, _, spec_snap_on = writer._snapshot_cache_writer_launch(
        kv, cache, slots, history, rows, 136, 128
    )
    k_comp_on, _, spec_comp_on = writer._compressed_cache_writer_launch(
        kv, cache, slots, 136, "swa", "deepseek_v41"
    )
    kv_3d = torch.empty((2, 64, 528), dtype=torch.uint8)
    k_glm_on, _, spec_glm_on = writer._glm_next_cache_writer_launch(kv, kv_3d, slots)
    assert k_snap_on.use_pdl is True
    assert k_comp_on.use_pdl is True
    assert k_glm_on.use_pdl is True
    assert spec_glm_on.version == 2
    assert spec_comp_on.version == 3

    monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "0")
    k_snap_off, _, spec_snap_off = writer._snapshot_cache_writer_launch(
        kv, cache, slots, history, rows, 136, 128
    )
    k_comp_off, _, spec_comp_off = writer._compressed_cache_writer_launch(
        kv, cache, slots, 136, "swa", "deepseek_v41"
    )
    k_glm_off, _, spec_glm_off = writer._glm_next_cache_writer_launch(kv, kv_3d, slots)
    assert k_snap_off.use_pdl is False
    assert k_comp_off.use_pdl is False
    assert k_glm_off.use_pdl is False
    assert spec_snap_on.hash_key != spec_snap_off.hash_key
    assert spec_comp_on.hash_key != spec_comp_off.hash_key
    assert spec_glm_on.hash_key != spec_glm_off.hash_key

    # 2. compile_cache_writer context_key distinguishes PDL state for SWA/snapshot writers.
    q_snap = snapshot_query().to_dict()
    monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "1")
    key_on = cw_mod._cache_writer_pdl_key(q_snap, 0)
    monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "0")
    key_off = cw_mod._cache_writer_pdl_key(q_snap, 0)
    assert key_on == (True,)
    assert key_off == (False,)


def test_h24_latent_scale_gating_and_mxfp8_inv_rope_query_validation():
    import inspect

    from b12x.attention._shared.mla import h24_decode, h24_prefill
    from b12x.attention._shared.mla.traits import ComputeMode, ModelType, ScaleFormat
    from b12x.attention.compressed_sparse_mla._tuning import (
        SparseMlaQuery,
        _validate_query as validate_mla_query,
    )

    # 1. H24 decode/prefill reject latent_scale != 1.0 in eligibility & launchers.
    fake_q = torch.empty((4, 24, 512), dtype=torch.bfloat16)
    assert (
        h24_decode.is_h24_decode_eligible(
            q_all=fake_q,
            model_type=int(ModelType.DSV41),
            compute_mode=int(ComputeMode.BF16),
            scale_format=int(ScaleFormat.NVFP4_E4M3),
            fp8_rope=False,
            per_token_len=True,
            latent_scale_per_token=False,
            v41_fp8_internal=False,
            topk=64,
            has_extra=False,
            extra_topk=0,
            latent_scale=0.5,
        )
        is False
    )
    assert (
        h24_prefill.is_h24_prefill_eligible(
            q=fake_q,
            model_type=int(ModelType.DSV41),
            compute_mode=int(ComputeMode.BF16),
            scale_format=int(ScaleFormat.NVFP4_E4M3),
            fp8_rope=False,
            latent_scale_per_token=False,
            fp8_internal=False,
            latent_scale=0.5,
        )
        is False
    )
    dummy = torch.empty((4,), dtype=torch.int32)
    with pytest.raises(ValueError, match="latent_scale == 1.0"):
        h24_decode.launch_h24_decode(
            fake_q,
            dummy,
            dummy,
            dummy,
            dummy,
            dummy,
            dummy,
            dummy,
            dummy,
            1.0,
            0.5,
            64,
            64,
            0,
            1,
            1,
            1,
            528,
            1,
            0,
            None,
            0,
            has_extra=False,
        )
    with pytest.raises(ValueError, match="latent_scale == 1.0"):
        h24_prefill.launch_h24_prefill(
            fake_q,
            dummy,
            dummy,
            dummy,
            dummy,
            fake_q,
            dummy,
            dummy,
            dummy,
            dummy,
            1.0,
            0.5,
            64,
            64,
            1,
            528,
            False,
            False,
            0,
            1,
            1,
            0,
        )

    # 2. SparseMlaQuery validates mxfp8_inv_rope_heads_per_group.
    base_q = SparseMlaQuery(
        cache_format="deepseek_v41",
        layout="compressed_dsv4",
        mode="extend",
        q_dtype="bfloat16",
        kv_dtype="uint8",
        num_q_heads=24,
        qk_head_dim=512,
        v_head_dim=512,
        swa_width=128,
        swa_page_size=64,
        indexed_width=256,
        indexed_page_size=64,
        query_rows=32,
        max_batch=32,
        max_kv_rows=0,
        max_page_table_width=384,
        max_q_chunks=None,
        decode_row_capacity=None,
        use_cuda_graph=False,
        q_shape=(32, 24, 512),
        q_stride=(24 * 512, 512, 1),
        q_alignment=16,
        swa_cache_shape=(8, 64 * 528),
        swa_cache_stride=(64 * 528, 1),
        swa_cache_alignment=16,
        indexed_cache_present=True,
        indexed_cache_shape=(8, 64 * 288),
        indexed_cache_stride=(64 * 288, 1),
        indexed_cache_alignment=16,
        attn_sink_present=True,
        return_lse=False,
        lse_scale="base2",
        output_mode="provided",
        mxfp8_inv_rope_heads_per_group=8,
    )
    validate_mla_query(base_q, None)
    for bad_changes in (
        {"mxfp8_inv_rope_heads_per_group": -1},
        {"mxfp8_inv_rope_heads_per_group": True},
        {"mxfp8_inv_rope_heads_per_group": 5},  # does not divide 24
        {"mode": "decode"},
        {"cache_format": "deepseek_v4"},
        {
            "fused_mxfp8_wo": True,
            "output_mode": "mxfp8_wo",
            "mxfp8_heads_per_group": 8,
            "mxfp8_positions_dtype": "int64",
            "mxfp8_cos_sin_dtype": "bfloat16",
            "mxfp8_cos_sin_stride": 64,
        },
    ):
        with pytest.raises((TypeError, ValueError)):
            validate_mla_query(replace(base_q, **bad_changes), None)

    # 3. Structural contract checks for Blocker #1 (disjoint SMEM is_last) and Blocker #2 (coherent loads under PDL).
    split_src = inspect.getsource(h24_prefill.H24PrefillSplitKernel._split_kernel_body)
    assert "reduce_addr + Int32(16)" in split_src
    assert "_split_arrive_elect_last" in split_src
    assert "coherent_loads=self.use_pdl" in split_src
    s0_src = inspect.getsource(h24_decode.s0_load_q24)
    assert "coherent_loads" in s0_src and "ld_global_v4_u32" in s0_src
    s7_src = inspect.getsource(h24_prefill._s7_epilogue_mxfp8_inv_rope_h24)
    assert "coherent_loads" in s7_src and "ld_global_u32" in s7_src
    merge_src = inspect.getsource(h24_prefill._fused_register_direct_sink_merge_prefill)
    assert "coherent_loads" in merge_src and "ld_global_u32" in merge_src
