# SPDX-License-Identifier: Apache-2.0
"""Regression tests for BVT persistent decode ep24 wraparound, 31-bit epoch rollover, and scratch coherence."""

from __future__ import annotations

import ast
import importlib.util
import pathlib
import struct

import pytest
import torch

_DECODE_DIR = (
    pathlib.Path(__file__).resolve().parents[4]
    / "flashinfer"
    / "experimental"
    / "b12x"
    / "decode"
)


def _read_decode_source(filename: str) -> str:
    return (_DECODE_DIR / filename).read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# CPU AST / source invariant checks
# ---------------------------------------------------------------------------


def test_bvt_scratch_loads_use_coherent_global_loads() -> None:
    """Intra-kernel-written scratch buffers must use coherent ld_global_* (not ld.global.nc)."""
    src = _read_decode_source("_bvt_layer.py")
    tree = ast.parse(src)

    assert "ld_global_nc_u32" not in src, (
        "Unused ld_global_nc_u32 import should not remain in _bvt_layer.py"
    )
    assert "_ld_global_v4_f32_nc" not in src, (
        "Non-coherent _ld_global_v4_f32_nc helper should not remain in _bvt_layer.py"
    )

    nc_scratch_hits: list[tuple[int, str, str]] = []
    nc_readonly_count = 0
    coherent_sf_u32 = 0
    coherent_sf_u8 = 0
    coherent_act_v4_u32 = 0
    coherent_splitk_v4_f32 = 0

    scratch_tokens = (
        "scale_flat_i64",
        "inter_sf_i64",
        "src_x0",
        "src_x1",
        "src_sf0",
        "src_sf1",
        "r_addr",
        "bvt_a_",
        "moe_inter_",
        "fc1_splitk",
    )
    readonly_tokens = (
        "w1_rates_ptr",
        "w1_offs_ptr",
        "w2_rates_ptr",
        "w2_offs_ptr",
        "rsg_base",
        "rsu_base",
        "rs_base",
    )

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        name = (
            fn.id
            if isinstance(fn, ast.Name)
            else (fn.attr if isinstance(fn, ast.Attribute) else "")
        )
        arg0 = ast.unparse(node.args[0]) if node.args else ""
        if "ld_nc" in name or "ld_global_nc" in name or name.endswith("_nc"):
            if any(tok in arg0 for tok in scratch_tokens):
                nc_scratch_hits.append((node.lineno, name, arg0))
            elif any(tok in arg0 for tok in readonly_tokens):
                nc_readonly_count += 1
        elif name == "ld_global_u32" and (
            "scale_flat_i64" in arg0 or "inter_sf_i64" in arg0
        ):
            coherent_sf_u32 += 1
        elif name == "ld_global_u8" and ("src_sf0" in arg0 or "src_sf1" in arg0):
            coherent_sf_u8 += 1
        elif name == "ld_global_v4_u32" and ("src_x0" in arg0 or "src_x1" in arg0):
            coherent_act_v4_u32 += 1
        elif name == "ld_global_v4_f32" and "r_addr" in arg0:
            coherent_splitk_v4_f32 += 1

    assert not nc_scratch_hits, (
        f"Found non-coherent .nc loads on intra-kernel scratch in _bvt_layer.py: {nc_scratch_hits}"
    )
    assert coherent_sf_u32 >= 4, (
        f"Expected >= 4 coherent ld_global_u32 scratch scale loads, found {coherent_sf_u32}"
    )
    assert coherent_sf_u8 >= 6, (
        f"Expected >= 6 coherent ld_global_u8 scratch scale loads, found {coherent_sf_u8}"
    )
    assert coherent_act_v4_u32 >= 6, (
        f"Expected >= 6 coherent ld_global_v4_u32 scratch activation loads, found {coherent_act_v4_u32}"
    )
    assert coherent_splitk_v4_f32 >= 2, (
        f"Expected >= 2 coherent ld_global_v4_f32 FC1 split-K partial loads, found {coherent_splitk_v4_f32}"
    )
    assert nc_readonly_count > 0, (
        "Read-only weight metadata and row-scale loads should retain b3_ld_nc_*"
    )


def test_bvt_ep24_rollover_and_min_amax_invariants() -> None:
    """Verify ep24 tag encoding, 31-bit rollover, ready-slot scrubbing, and 1e-4 min_amax floor."""
    src = _read_decode_source("_bvt_layer.py")
    assert "_LOCAL_EPOCH_ROLLOVER = 0x7FFFFFFE" in src
    assert "_READY_TILE_EPOCH_MASK = 0x003FFFFF" in src
    assert "_READY_TILE_EPOCH_TAG = 0x00400000" in src
    assert "0x00FFFFFF" not in src, (
        "Raw 0x00FFFFFF mask allows ep24 == 0 wraparound and must not appear in _bvt_layer.py"
    )
    assert src.count("Int32(_READY_TILE_EPOCH_MASK)") >= 2
    assert src.count("Int32(_READY_TILE_EPOCH_TAG)") >= 2
    # All 4 Phase 1 / FFN-only mlp_tile_pushed_off reset paths must scrub ffn_dag_ctrl_off + 13 * 128.
    assert src.count("layout.ffn_dag_ctrl_off + 13 * 128") >= 6, (
        "Expected 4 ready-tile scrub sites + 1 producer + 1 consumer for ffn_dag_ctrl_off + 13 * 128"
    )
    assert src.count("Float32(1e-4)") >= 1, (
        "FFN-only unrotated MXFP8 quantizer in _bvt_layer.py must floor amax >= 1e-4"
    )
    assert "is_zero_blk = max_abs == Float32(0.0)" in src, (
        "FFN-only quantizer in _bvt_layer.py must capture zero-block check before 1e-4 floor"
    )
    assert src.index("is_zero_blk = max_abs == Float32(0.0)") < src.index(
        "fmax_f32(max_abs, Float32(1e-4))"
    )

    mhc_src = _read_decode_source("_mhc_norm.py")
    assert "Float32(1e-4)" in mhc_src, (
        "rmsnorm_bvt_mxfp8_tile_warp unrotated MXFP8 quantizer must floor amax >= 1e-4"
    )
    assert "is_zero_blk = max_abs == Float32(0.0)" in mhc_src, (
        "rmsnorm_bvt_mxfp8_tile_warp must capture zero-block check before 1e-4 floor"
    )
    assert mhc_src.index("is_zero_blk = max_abs == Float32(0.0)") < mhc_src.index(
        "fmax_f32(max_abs, Float32(1e-4))"
    )


# ---------------------------------------------------------------------------
# SM120 CUDA regression tests: ep24 wraparound & 31-bit epoch rollover
# ---------------------------------------------------------------------------


def _read_i32_from_scratch(scratch: torch.Tensor, byte_off: int) -> int:
    raw = bytes(scratch[byte_off : byte_off + 4].cpu().tolist())
    return struct.unpack("<i", raw)[0]


def _write_i32_to_scratch(scratch: torch.Tensor, byte_off: int, value: int) -> None:
    raw = struct.pack("<i", int(value))
    scratch[byte_off : byte_off + 4] = torch.tensor(
        list(raw), dtype=torch.uint8, device=scratch.device
    )


def _read_u32_slice_from_scratch(
    scratch: torch.Tensor, byte_off: int, count: int
) -> list[int]:
    raw = bytes(scratch[byte_off : byte_off + count * 4].cpu().tolist())
    return list(struct.unpack(f"<{count}I", raw))


def _write_u32_slice_to_scratch(
    scratch: torch.Tensor, byte_off: int, values: list[int]
) -> None:
    raw = struct.pack(f"<{len(values)}I", *[int(v) & 0xFFFFFFFF for v in values])
    scratch[byte_off : byte_off + len(values) * 4] = torch.tensor(
        list(raw), dtype=torch.uint8, device=scratch.device
    )


def _load_bvt_test_helpers():
    try:
        from . import test_bvt_decode_layer_cuda as mod

        return mod
    except ImportError:
        spec = importlib.util.spec_from_file_location(
            "test_bvt_decode_layer_cuda",
            pathlib.Path(__file__).with_name("test_bvt_decode_layer_cuda.py"),
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod


@pytest.mark.parametrize(
    ("m", "max_tokens", "ffn_only"),
    [
        (16, 16, False),  # SmallM full-layer overlapped drain (rows=16 > 8)
        (16, 16, True),  # SmallM FFN-only overlapped drain
        (32, 64, False),  # MidM full-layer overlapped drain
    ],
)
def test_bvt_overlapped_drain_ep24_wraparound_and_epoch_rollover_cuda(
    m: int, max_tokens: int, ffn_only: bool
) -> None:
    """Verify BVT use_p4_overlapped_drain survives 24-bit ep24 wraparound and 31-bit epoch rollover."""
    from b12x.decode import (
        EPILOGUE_FUSED_NEXT_PRE_ATTN,
        compile_bvt_decode_layer,
        init_bvt_decode_scratch,
    )

    helpers = _load_bvt_test_helpers()
    helpers._require_sm120(1)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)

    hidden_size = 5120
    inter_local = 576
    experts = 32
    top_k = 6
    local_groups = 2
    rank_dim = 1024
    group_width = 4096
    shared_inter = 256
    num_tiles = hidden_size // 256

    runner = compile_bvt_decode_layer(
        0,
        hidden_size=hidden_size,
        inter_local=inter_local,
        experts=experts,
        top_k=top_k,
        local_groups=local_groups,
        rank_dim=rank_dim,
        group_width=group_width,
        shared_inter=shared_inter,
        world_size=1,
        rank=0,
        max_tokens=max_tokens,
        epilogue_mode=EPILOGUE_FUSED_NEXT_PRE_ATTN,
        swiglu_limit=10.0,
        ffn_only=ffn_only,
    )
    d = helpers._build_layer_inputs(
        rank=0,
        m=m,
        hidden_size=hidden_size,
        inter_local=inter_local,
        experts=experts,
        local_groups=local_groups,
        rank_dim=rank_dim,
        group_width=group_width,
        shared_inter=shared_inter,
        device=device,
    )
    bt = d["bvt_tensors"]
    layout = runner.layout
    scratch = torch.empty((layout.total_bytes,), dtype=torch.uint8, device=device)
    init_bvt_decode_scratch(scratch, layout)

    g_ffn = torch.Generator(device=device).manual_seed(7770 + m)
    attn_in = (
        (torch.randn((m, hidden_size), generator=g_ffn, device=device) * 0.25).to(
            torch.bfloat16
        )
        if ffn_only
        else d["attn_out"]
    )

    def _run_once():
        out = helpers._alloc_outputs(m, hidden_size, device)
        runner(
            attn_out=attn_in,
            resid_in=d["resid_in"],
            resid_out=out["resid_out"],
            w1_codes=bt["w1_codes"],
            w1_offsets=bt["w1_offsets"],
            w1_rates=bt["w1_rates"],
            w1_scales=bt["w1_scales"],
            w2_codes=bt["w2_codes"],
            w2_offsets=bt["w2_offsets"],
            w2_rates=bt["w2_rates"],
            w2_scales=bt["w2_scales"],
            lut_u16=bt["lut_u16"],
            router_w=d["router_w"],
            scratch=scratch,
            positions=None if ffn_only else d["positions"],
            cos_sin=None if ffn_only else d["cos_sin"],
            wo_a_w=None if ffn_only else d["wo_a_w"],
            wo_a_s=None if ffn_only else d["wo_a_s"],
            wo_b_w=None if ffn_only else d["wo_b_w"],
            wo_b_s=None if ffn_only else d["wo_b_s"],
            attn_fn=None if ffn_only else d["attn_fn"],
            attn_scale=None if ffn_only else d["attn_scale"],
            attn_bias=None if ffn_only else d["attn_bias"],
            ffn_norm_w=d["ffn_norm_w"],
            ffn_fn=d["ffn_fn"],
            ffn_scale=d["ffn_scale"],
            ffn_bias=d["ffn_bias"],
            next_norm_w=d["next_norm_w"],
            correction_bias=d["correction_bias"],
            sh_gu_w=d["sh_gu_w"],
            sh_gu_s=d["sh_gu_s"],
            sh_down_w=d["sh_down_w"],
            sh_down_s=d["sh_down_s"],
            next_y_norm=out["next_y_norm"],
            next_y_fp8=out["next_y_fp8"],
            next_y_sf_rows=out["next_y_sf_rows"],
            next_y_sf_mma=out["next_y_sf_mma"],
            next_pre_mix=out["next_pre_mix"],
        )
        torch.cuda.synchronize(device)
        return (
            out["resid_out"],
            out["next_y_norm"],
            out["next_y_fp8"],
            out["next_pre_mix"],
        )

    # 1. Baseline at epoch 0 -> 1.
    ref_resid, ref_norm, ref_fp8, ref_pre = _run_once()
    assert _read_i32_from_scratch(scratch, layout.epoch_word_off) == 1
    ready_off = layout.ffn_dag_ctrl_off + 13 * 128
    ready_words = _read_u32_slice_from_scratch(scratch, ready_off, num_tiles)
    expected_ep1 = (1 & 0x003FFFFF) | 0x00400000
    assert all((w >> 8) == expected_ep1 for w in ready_words), (
        f"Expected overlapped drain ready-tile tag 0x{expected_ep1:06x}, got {[hex(w) for w in ready_words]}"
    )
    assert sorted(w & 0xFF for w in ready_words) == list(range(num_tiles))

    # 2. Seed epoch_word_off = 0x00FFFFFF with zeroed ready-tile slots (exact 2^24 wraparound bug).
    init_bvt_decode_scratch(scratch, layout)
    _write_i32_to_scratch(scratch, layout.epoch_word_off, 0x00FFFFFF)
    r_wrap0, n_wrap0, f_wrap0, p_wrap0 = _run_once()
    assert _read_i32_from_scratch(scratch, layout.epoch_word_off) == 0x01000000
    ready_wrap0 = _read_u32_slice_from_scratch(scratch, ready_off, num_tiles)
    expected_ep_wrap0 = (0x01000000 & 0x003FFFFF) | 0x00400000
    assert expected_ep_wrap0 != 0
    assert all((w >> 8) == expected_ep_wrap0 for w in ready_wrap0)
    assert sorted(w & 0xFF for w in ready_wrap0) == list(range(num_tiles))
    assert torch.equal(r_wrap0, ref_resid)
    assert torch.equal(n_wrap0, ref_norm)
    assert torch.equal(f_wrap0, ref_fp8)
    assert torch.equal(p_wrap0, ref_pre)

    # 3. Continue across 0x01000000 -> 0x01000001.
    r_wrap1, n_wrap1, f_wrap1, p_wrap1 = _run_once()
    assert _read_i32_from_scratch(scratch, layout.epoch_word_off) == 0x01000001
    ready_wrap1 = _read_u32_slice_from_scratch(scratch, ready_off, num_tiles)
    expected_ep_wrap1 = (0x01000001 & 0x003FFFFF) | 0x00400000
    assert all((w >> 8) == expected_ep_wrap1 for w in ready_wrap1)
    assert sorted(w & 0xFF for w in ready_wrap1) == list(range(num_tiles))
    assert torch.equal(r_wrap1, ref_resid)
    assert torch.equal(n_wrap1, ref_norm)
    assert torch.equal(f_wrap1, ref_fp8)
    assert torch.equal(p_wrap1, ref_pre)

    # 4. Pre-poison every ready-tile slot with colliding stale (expected_ep_wrap0 << 8) | 0
    #    at epoch_word_off = 0x00FFFFFF; Phase 1/FFN-only clear must scrub stale tags before Phase 4.
    init_bvt_decode_scratch(scratch, layout)
    _write_i32_to_scratch(scratch, layout.epoch_word_off, 0x00FFFFFF)
    _write_u32_slice_to_scratch(
        scratch, ready_off, [(expected_ep_wrap0 << 8) | 0] * num_tiles
    )
    r_stale, n_stale, f_stale, p_stale = _run_once()
    assert _read_i32_from_scratch(scratch, layout.epoch_word_off) == 0x01000000
    ready_stale = _read_u32_slice_from_scratch(scratch, ready_off, num_tiles)
    assert all((w >> 8) == expected_ep_wrap0 for w in ready_stale)
    assert sorted(w & 0xFF for w in ready_stale) == list(range(num_tiles))
    assert torch.equal(r_stale, ref_resid)
    assert torch.equal(n_stale, ref_norm)
    assert torch.equal(f_stale, ref_fp8)
    assert torch.equal(p_stale, ref_pre)

    # 5. Seed 31-bit rollover epoch_word_off = 0x7FFFFFFE with stale sense=1 words;
    #    must cooperatively zero sync_bytes, run cleanly at epoch 1, then advance 1 -> 2.
    init_bvt_decode_scratch(scratch, layout)
    _write_i32_to_scratch(scratch, layout.epoch_word_off, 0x7FFFFFFE)
    _write_i32_to_scratch(scratch, layout.epoch_word_off + 256, 0x7FFFFFFE)
    for slot in range(12):
        _write_i32_to_scratch(scratch, layout.sync_sense_off + slot * 128, 1)
    for slot in (1, 3, 4, 9):
        _write_i32_to_scratch(scratch, layout.ffn_dag_ctrl_off + slot * 128, 1)
    r_roll1, n_roll1, f_roll1, p_roll1 = _run_once()
    assert _read_i32_from_scratch(scratch, layout.epoch_word_off) == 1
    assert torch.equal(r_roll1, ref_resid)
    assert torch.equal(n_roll1, ref_norm)
    assert torch.equal(f_roll1, ref_fp8)
    assert torch.equal(p_roll1, ref_pre)

    r_roll2, n_roll2, _, _ = _run_once()
    assert _read_i32_from_scratch(scratch, layout.epoch_word_off) == 2
    assert torch.equal(r_roll2, ref_resid)
    assert torch.equal(n_roll2, ref_norm)
