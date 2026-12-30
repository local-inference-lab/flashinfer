"""CPU contract and SM120 CUDA parity tests for Mistral 5 decode megakernels, Tile-AR 128-col/4-bank, and Compact-Sparse C2 MoE."""

from __future__ import annotations

from datetime import timedelta
import os
from pathlib import Path
import socket
import warnings

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from b12x._lib.utils import device as device_utils
from b12x._lib.utils.device import track_capture_min_compute_sms
from b12x.decode import _mistral5_compact as compact_mod
from b12x.decode import _mistral5_finish as finish_mod
from b12x.decode import _mistral5_gdp as gdp_mod
from b12x.decode import _mistral5_moe as moe_mod
from b12x.decode import _mistral5_prefill_sparse as prefill_sp_mod
from b12x.decode import _mistral5_routed as routed_mod
from b12x.decode import _mistral5_routed_sparse as routed_sp_mod
from b12x.decode._tile_ar import (
    LAMPORT_MAX_BANKS,
    TILE_COLS,
    TILE_COLS_128,
    TileAllReduceKernel,
    compile_tile_allreduce,
    decode_channel_sentinel_params,
    encode_slot_mode,
    tile_ar_bank_geometry,
    tile_ar_required_packs,
    validate_tile_ar_ipc_params,
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _require_sm120(min_gpus: int = 1) -> None:
    if (
        not torch.cuda.is_available()
        or torch.cuda.device_count() < min_gpus
        or torch.cuda.get_device_capability(0) != (12, 0)
    ):
        pytest.skip(f"requires >= {min_gpus} SM120 CUDA GPU(s)")


def _mock_active_sms(
    monkeypatch: pytest.MonkeyPatch, initial: int = 188
) -> dict[str, int]:
    state = {"sms": initial}
    monkeypatch.setattr(device_utils, "_offline_compile_active", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(
        device_utils,
        "_normalize_cuda_device",
        lambda _dev=None: (torch.device("cuda", 0), 0),
    )
    monkeypatch.setattr(
        device_utils,
        "_active_green_ctx_sm_count",
        lambda _ordinal, *, stream=None: state["sms"],
    )
    return state


def _clamped_relu2_ref(
    x: torch.Tensor, clamp_scale: float = 16.0, *, round_before_square: bool = True
) -> torch.Tensor:
    y = clamp_scale * torch.tanh(x.float() / clamp_scale)
    if round_before_square:
        y = y.to(torch.bfloat16).float()
    r = torch.relu(y)
    return r * r


def _dequant_mxfp4(w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """Dequantize packed MXFP4 ``w [..., K//2]`` uint8 + ``s [..., K//32]`` UE8M0 to float32."""
    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32, device=w.device
    )
    lo = w & 0x0F
    hi = (w >> 4) & 0x0F
    nib = torch.stack((lo, hi), dim=-1).reshape(*w.shape[:-1], w.shape[-1] * 2)
    mag = lut[(nib & 0x07).long()]
    sgn = torch.where((nib & 0x08) != 0, -1.0, 1.0)
    scales = torch.pow(2.0, s.float() - 127.0).repeat_interleave(32, dim=-1)
    return sgn * mag * scales


def test_cpu_tile_ar_4bank_and_128col_geometry():
    # 128-col geometry works for hidden_size divisible by 128 (e.g., 5632 = 44 * 128).
    rs_packs, bank_packs = tile_ar_required_packs(
        16, 5632, two_shot=True, tile_cols=TILE_COLS_128
    )
    assert rs_packs == 16 * (5632 // 8)
    assert bank_packs == 2 * rs_packs

    # 4-bank rotation is selected when shard_packs >= 4 * bank_packs.
    nb, stride, ag_off = tile_ar_bank_geometry(
        16,
        5632,
        4 * bank_packs,
        two_shot=True,
        tile_cols=TILE_COLS_128,
        max_banks=LAMPORT_MAX_BANKS,
    )
    assert (nb, stride, ag_off) == (4, bank_packs, rs_packs)

    # Falls back to 3 banks when 3 <= shard_packs / bank_packs < 4, and 2 banks when 2 <= ratio < 3.
    nb3, stride3, _ = tile_ar_bank_geometry(
        16,
        5632,
        3 * bank_packs,
        two_shot=True,
        tile_cols=TILE_COLS_128,
        max_banks=LAMPORT_MAX_BANKS,
    )
    assert (nb3, stride3) == (3, bank_packs)

    nb2_from4, stride2_from4, ag2_from4 = tile_ar_bank_geometry(
        16,
        5632,
        2 * bank_packs,
        two_shot=True,
        tile_cols=TILE_COLS_128,
        max_banks=LAMPORT_MAX_BANKS,
    )
    assert (nb2_from4, stride2_from4, ag2_from4) == (2, bank_packs, rs_packs)

    nb2_from3, stride2_from3, _ = tile_ar_bank_geometry(
        16,
        5632,
        2 * bank_packs,
        two_shot=True,
        tile_cols=TILE_COLS_128,
        max_banks=3,
    )
    assert (nb2_from3, stride2_from3) == (2, bank_packs)

    # Reject invalid tile_cols, max_banks, and misaligned hidden_size.
    with pytest.raises(ValueError, match="tile_cols"):
        tile_ar_required_packs(4, 512, two_shot=False, tile_cols=64)
    with pytest.raises(ValueError, match="max_banks"):
        tile_ar_bank_geometry(4, 512, 4096, two_shot=False, max_banks=5)
    with pytest.raises(ValueError, match="hidden_size % 256"):
        tile_ar_required_packs(4, 5760, two_shot=False, tile_cols=TILE_COLS)

    # IPC validation accepts 128-col + 4-bank geometry.
    validate_tile_ar_ipc_params(
        label="test",
        world_size=2,
        tokens=16,
        hidden_size=5632,
        two_shot=True,
        num_banks=4,
        peer_table_address=0x1000,
        signal_table_address=0x2000,
        shard_packs=4 * bank_packs,
        region_packs=8 * bank_packs,
        bank_stride_packs=bank_packs,
        ag_off_packs=rs_packs,
        tile_cols=TILE_COLS_128,
    )

    k = TileAllReduceKernel(
        5632,
        world_size=2,
        rank=0,
        transport="rsag",
        num_banks=4,
        tile_cols=TILE_COLS_128,
    )
    assert k.tile_cols == TILE_COLS_128
    assert k.num_banks == 4


def test_cpu_mistral5_kernel_validation_and_scratch_layouts():
    # Scratch layouts are monotonically sized and total_bytes >= sync_bytes + work_bytes.
    gdp_l = gdp_mod.compute_mistral5_gdp_wo_ar_scratch_layout(
        max_tokens=16, hidden_size=5632
    )
    assert gdp_l.total_bytes >= gdp_l.sync_bytes + gdp_l.work_bytes > 0

    fin_l = finish_mod.compute_mistral5_finish_scratch_layout(
        max_tokens=16, hidden_size=5632, latent_dim=1536, shared_inter=1792
    )
    assert fin_l.total_bytes >= fin_l.sync_bytes + fin_l.work_bytes > 0

    moe_l = moe_mod.compute_mistral5_moe_scratch_layout(
        max_tokens=16, hidden_size=5632, latent_dim=1536
    )
    assert moe_l.total_bytes >= moe_l.sync_bytes + moe_l.work_bytes > 0

    rt_l = routed_mod.compute_mistral5_routed_scratch_layout(
        max_tokens=16, latent_dim=1536, inter_local=1792
    )
    assert rt_l.total_bytes >= rt_l.sync_bytes + rt_l.work_bytes > 0

    sp_rt_l = routed_sp_mod.compute_mistral5_sparse_routed_scratch_layout(
        max_tokens=16, latent_dim=1536, inter_local=1792
    )
    assert sp_rt_l.total_bytes >= sp_rt_l.sync_bytes + sp_rt_l.work_bytes > 0

    sp_pf_l = prefill_sp_mod.compute_mistral5_sparse_prefill_scratch_layout(
        max_tokens=256, latent_dim=1536, inter_local=1792, experts=128, top_k=8
    )
    assert sp_pf_l.work_bytes > 0

    # Nit #2: latent_dim > 2048 (> 16 128-col half-warp tiles) fails fast in __init__.
    with pytest.raises(ValueError, match="<= 16"):
        finish_mod.Mistral5LatentArNormKernel(latent_dim=2176, world_size=2)
    with pytest.raises(ValueError, match="<= 16"):
        finish_mod.Mistral5Sh1LatentArNormKernel(latent_dim=2176, world_size=2)
    with pytest.raises(ValueError, match="<= 16"):
        finish_mod.Mistral5FinishCombineKernel(latent_dim=2176, world_size=2)

    # Round-3 Blocker 1: Mistral5FinishCombineKernel geometry & tail-K / SMEM / mid-M contracts.
    fin_k16 = finish_mod.Mistral5FinishCombineKernel(
        hidden_size=5632,
        latent_dim=2048,
        shared_inter=1792,
        world_size=2,
        max_tokens=16,
        fuse_shared=True,
    )
    assert fin_k16.num_latent_tiles128 == 16
    assert fin_k16.ctrl_offset >= 2048 * 2 + 256
    assert fin_k16.is_small_m is True

    fin_k32 = finish_mod.Mistral5FinishCombineKernel(
        hidden_size=5632,
        latent_dim=2048,
        shared_inter=1792,
        world_size=4,
        max_tokens=32,
        fuse_shared=True,
    )
    assert fin_k32.is_small_m is False
    assert fin_k32.ep_parts == 1
    assert fin_k32.ctrl_offset >= 2048 * 2 + 256

    with pytest.raises(ValueError, match="shared_inter % 128 == 0"):
        finish_mod.Mistral5FinishCombineKernel(
            hidden_size=5632,
            latent_dim=1536,
            shared_inter=1856,
            world_size=4,
            max_tokens=16,
            fuse_shared=True,
        )
    with pytest.raises(ValueError, match="latent_dim // world_size % 64 == 0"):
        finish_mod.Mistral5FinishCombineKernel(
            hidden_size=5632,
            latent_dim=1408,
            shared_inter=1792,
            world_size=4,
            max_tokens=16,
            fuse_shared=True,
        )
    with pytest.raises(ValueError, match="max_tokens"):
        finish_mod.Mistral5FinishCombineKernel(
            hidden_size=5632,
            latent_dim=1536,
            shared_inter=1792,
            world_size=4,
            max_tokens=256,
            fuse_shared=True,
        )
    with pytest.raises(ValueError, match="hidden_size % 512 == 0"):
        finish_mod.Mistral5Sh1LatentArNormKernel(
            hidden_size=5760, latent_dim=1536, shared_inter=1792, world_size=4
        )

    # Nit #3: experts > 512 fails fast in Mistral5LatentMoEDecodeKernel.__init__.
    with pytest.raises(ValueError, match="<= 512"):
        moe_mod.Mistral5LatentMoEDecodeKernel(experts=528)

    # Blocker 1, 2 & 3 invariants across decode/_mistral5_*.py source files.
    decode_dir = Path(gdp_mod.__file__).resolve().parent
    finish_src = (decode_dir / "_mistral5_finish.py").read_text(encoding="utf-8")
    assert "smem_base + Int32(3584)" not in finish_src
    assert "smem_base + Int32(self.latent_dim * 2 + 64)" in finish_src
    assert "elif const_expr(self.max_tokens <= 8):" in finish_src
    assert "epilogue_kind=0" in finish_src
    # Both Mistral5UpAddArWideResKernel and Mistral5FinishCombineKernel dispatch _bf16_up_midm_k64_n32_cta.
    assert finish_src.count("_bf16_up_midm_k64_n32_cta(") >= 2

    for fname in ("_mistral5_gdp.py", "_mistral5_finish.py"):
        src = (decode_dir / fname).read_text(encoding="utf-8")
        assert "if unit_in_cta < Int32(owned_per_row):" not in src
        assert "while oi < Int32(owned_per_row):" in src
        assert "ld_global_nc_f32(ep_sq_base" not in src
    for fname in (
        "_mistral5_gdp.py",
        "_mistral5_finish.py",
        "_mistral5_moe.py",
        "_mistral5_routed.py",
        "_mistral5_routed_sparse.py",
        "_mistral5_prefill_sparse.py",
    ):
        src = (decode_dir / fname).read_text(encoding="utf-8")
        assert "_ld_global_nc_i32" not in src
        for forbidden in (
            "ld_global_nc_u32(sf_row_b",
            "ld_global_nc_u32(mask_row_base",
            "ld_global_nc_u32(\n                Int64(fc1_worklist.toint())",
            "ld_global_nc_u32(nz_tile_base",
            "ld_global_nc_u32(sf_g_base",
            "ld_global_nc_u32(x_sf_base",
            "ld_global_nc_u16_zext_u32(\n                    inter_row_base",
            "ld_global_nc_u16_zext_u32(\n                                a_pair_ptr",
            "ld_global_nc_u8(a_sf_row",
        ):
            assert forbidden not in src, (
                f"stale non-coherent read {forbidden!r} in {fname}"
            )


def test_cpu_mistral5_spin_wait_require_min_compute_sms_and_scratch_guards(
    monkeypatch: pytest.MonkeyPatch,
):
    state = _mock_active_sms(monkeypatch, initial=188)
    launched: list[tuple[str, tuple]] = []

    def _fake_run_compiled(fn, args):
        launched.append((str(fn), args))

    # --- 1. _mistral5_gdp.py ---
    monkeypatch.setattr(gdp_mod, "run_compiled", _fake_run_compiled)
    monkeypatch.setattr(gdp_mod, "cuda_device_context", lambda _d: _nullctx())
    monkeypatch.setattr(
        gdp_mod, "cuda_stream_from_int_or_current", lambda s, _d=None: s
    )
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _d=None: 0)

    gdp_kernel = gdp_mod.Mistral5GdpWoArWideResKernel(
        hidden_size=5632, output_dim=640, world_size=1, max_tokens=16
    )
    gdp_layout = gdp_kernel.scratch_layout()
    gdp_bundle = gdp_mod._CompiledMistral5GdpWoArBundle(
        "gdp_prog", gdp_kernel, gdp_layout, 3
    )
    monkeypatch.setattr(
        gdp_mod, "_compile_mistral5_gdp_wo_ar_cubin", lambda **_kw: gdp_bundle
    )
    gdp_mod.compile_mistral5_gdp_wo_ar_decode.cache_clear()
    try:
        runner = gdp_mod.compile_mistral5_gdp_wo_ar_decode(
            0, hidden_size=5632, output_dim=640, world_size=1, max_tokens=16
        )
        gated = torch.zeros((2, 640), dtype=torch.bfloat16)
        wo_w = torch.zeros((5632, 640), dtype=torch.uint8)
        wo_s = torch.zeros((5632, 20), dtype=torch.uint8)
        wo_local = torch.zeros((2, 5632), dtype=torch.bfloat16)
        ntok = torch.tensor([2], dtype=torch.int32)
        out1 = torch.zeros((2, 5632), dtype=torch.bfloat16)
        streams = torch.zeros((2, 3, 5632), dtype=torch.bfloat16)
        logit3 = torch.zeros((3,), dtype=torch.float32)
        norm_w = torch.ones((5632,), dtype=torch.bfloat16)
        gdp_kw = dict(
            gated=gated,
            wo_w=wo_w,
            wo_s=wo_s,
            wo_local_out=wo_local,
            num_tokens=ntok,
            out1=out1,
            streams=streams,
            write_logit=logit3,
            retention_logit=logit3,
            read_logit1=logit3,
            norm_w1=norm_w,
        )

        # Undersized scratch with work_scratch=None fails closed (no per-call torch.empty!).
        tiny_scratch = torch.zeros((gdp_layout.sync_bytes,), dtype=torch.uint8)
        with pytest.raises(ValueError, match="scratch"):
            runner(scratch=tiny_scratch, **gdp_kw)

        full_scratch = torch.zeros((gdp_layout.total_bytes,), dtype=torch.uint8)
        # grid_ctas = 176 + 2 * 4 = 184, bpsm = 3 -> ceil(184 / 3) = 62 SMs required.
        state["sms"] = 48  # GB10-like SM count fails closed instead of hanging!
        with pytest.raises(ValueError, match="co-resident SMs"):
            runner(scratch=full_scratch, **gdp_kw)

        state["sms"] = 188
        launched.clear()
        with track_capture_min_compute_sms() as tracker:
            runner(scratch=full_scratch, **gdp_kw)
        assert tracker["min_compute_sms"] == 62
        assert len(launched) == 1
    finally:
        gdp_mod.compile_mistral5_gdp_wo_ar_decode.cache_clear()

    # --- 2. _mistral5_finish.py (all 3 launch paths) ---
    monkeypatch.setattr(finish_mod, "run_compiled", _fake_run_compiled)
    monkeypatch.setattr(finish_mod, "cuda_device_context", lambda _d: _nullctx())
    monkeypatch.setattr(
        finish_mod, "cuda_stream_from_int_or_current", lambda s, _d=None: s
    )
    for mode_name, compiled_k1, is_fused_2k, kernel_obj in (
        (
            "2k_nonfused",
            "fin_k1",
            False,
            finish_mod.Mistral5UpAddArWideResKernel(
                hidden_size=5632, latent_dim=1536, world_size=1, max_tokens=16
            ),
        ),
        (
            "2k_fused",
            "fin_sh1_k1",
            True,
            finish_mod.Mistral5FusedSh2UpArWideResKernel(
                hidden_size=5632,
                latent_dim=1536,
                shared_inter=1792,
                world_size=1,
                max_tokens=4,
            ),
        ),
        (
            "single_kernel",
            None,
            False,
            finish_mod.Mistral5FinishCombineKernel(
                hidden_size=5632,
                latent_dim=1536,
                shared_inter=1792,
                world_size=1,
                max_tokens=4,
                fuse_shared=True,
                absorb_mwr=True,
            ),
        ),
    ):
        fin_layout = kernel_obj.scratch_layout()
        fin_bundle = finish_mod._CompiledMistral5FinishBundle(
            f"fin_k2_{mode_name}",
            kernel_obj,
            fin_layout,
            3,
            compiled_k1=compiled_k1,
            is_fused_2k=is_fused_2k,
        )
        monkeypatch.setattr(
            finish_mod, "_compile_mistral5_finish_cubin", lambda **_kw: fin_bundle
        )
        finish_mod.compile_mistral5_finish_combine_decode.cache_clear()
        try:
            runner = finish_mod.compile_mistral5_finish_combine_decode(
                0, hidden_size=5632, latent_dim=1536, world_size=1, max_tokens=4
            )
            loc = torch.zeros((2, 1536), dtype=torch.bfloat16)
            rnw = torch.ones((1536,), dtype=torch.bfloat16)
            upw = torch.zeros((5632, 1536), dtype=torch.bfloat16)
            out1 = torch.zeros((2, 5632), dtype=torch.bfloat16)
            out2 = torch.zeros((2, 5632), dtype=torch.bfloat16)
            shared_buf = torch.zeros((2, 5632), dtype=torch.bfloat16)
            streams_f = torch.zeros((2, 3, 5632), dtype=torch.bfloat16)
            valid_f = torch.tensor([2], dtype=torch.int32)
            logit_f = torch.zeros((3,), dtype=torch.float32)
            norm_f = torch.ones((5632,), dtype=torch.bfloat16)
            sh_w1_f = torch.zeros((1792, 5632), dtype=torch.bfloat16)
            sh_w2_f = torch.zeros((5632, 1792), dtype=torch.bfloat16)
            fin_kw = dict(
                local_latent=loc,
                routed_norm_w=rnw,
                up_w=upw,
                out1=out1,
                out2=out2,
                shared_local=shared_buf,
                ffn_in=shared_buf,
                mixer_local=shared_buf,
                streams_or_resid=streams_f,
                valid_or_pos=valid_f,
                sh_w1=sh_w1_f,
                sh_w2=sh_w2_f,
                mixer_write_logit=logit_f,
                mixer_retention_logit=logit_f,
                ffn_read_logit=logit_f,
                ffn_norm_w=norm_f,
                write_logit=logit_f,
                retention_logit=logit_f,
                read_logit1=logit_f,
                norm_w1=norm_f,
                read_logit2=logit_f,
                norm_w2=norm_f,
            )

            # Undersized scratch rejected when work_scratch=None.
            with pytest.raises(ValueError, match="scratch"):
                runner(
                    scratch=torch.zeros((fin_layout.sync_bytes,), dtype=torch.uint8),
                    **fin_kw,
                )

            full_s = torch.zeros((fin_layout.total_bytes,), dtype=torch.uint8)
            # 176 + 8 = 184 CTAs, bpsm = 3 -> 62 SMs required; 48 SMs fails closed.
            state["sms"] = 48
            with pytest.raises(ValueError, match="co-resident SMs"):
                runner(scratch=full_s, **fin_kw)

            state["sms"] = 188
            launched.clear()
            with track_capture_min_compute_sms() as tracker:
                runner(scratch=full_s, **fin_kw)
            assert tracker["min_compute_sms"] == 62
            assert len(launched) == (1 if compiled_k1 is None else 2)
        finally:
            finish_mod.compile_mistral5_finish_combine_decode.cache_clear()

    # --- 3. _mistral5_moe.py ---
    monkeypatch.setattr(moe_mod, "run_compiled", _fake_run_compiled)
    monkeypatch.setattr(moe_mod, "cuda_device_context", lambda _d: _nullctx())
    monkeypatch.setattr(
        moe_mod, "cuda_stream_from_int_or_current", lambda s, _d=None: s
    )
    moe_kernel = moe_mod.Mistral5LatentMoEDecodeKernel(
        hidden_size=5632,
        latent_dim=1536,
        inter_local=1792,
        shared_inter=1792,
        experts=64,
        top_k=4,
        world_size=1,
        max_tokens=4,
        epilogue_mode=moe_mod.M5_EPILOGUE_COMBINED_ONLY,
        active_mode=moe_mod.M5_ACTIVE_ALL,
        has_bias=False,
    )
    moe_layout = moe_kernel.scratch_layout()
    moe_bundle = moe_mod._CompiledMistral5MoEBundle(
        compiled="moe_prog",
        kernel=moe_kernel,
        layout=moe_layout,
        measured_bpsm=1,
        resolved_pack=moe_kernel.weight_pack,
    )
    monkeypatch.setattr(
        moe_mod, "_compile_mistral5_moe_cubin", lambda *_a, **_kw: moe_bundle
    )
    moe_mod.compile_mistral5_moe_decode.cache_clear()
    try:
        runner = moe_mod.compile_mistral5_moe_decode(
            0,
            hidden_size=5632,
            latent_dim=1536,
            inter_local=1792,
            shared_inter=1792,
            experts=64,
            top_k=4,
            world_size=1,
            max_tokens=4,
            epilogue_mode=moe_mod.M5_EPILOGUE_COMBINED_ONLY,
            active_mode=moe_mod.M5_ACTIVE_ALL,
            has_bias=False,
        )
        raw_s = torch.zeros((moe_layout.total_bytes + 256,), dtype=torch.uint8)
        align_off = (-int(raw_s.data_ptr())) % 256
        dummy_s = raw_s[align_off : align_off + moe_layout.total_bytes]
        t_in = torch.zeros((2, 5632), dtype=torch.bfloat16)
        t_rnw = torch.ones((1536,), dtype=torch.bfloat16)
        t_up = torch.zeros((5632, 1536), dtype=torch.bfloat16)
        t_sh1 = torch.zeros((1792, 5632), dtype=torch.bfloat16)
        t_sh2 = torch.zeros((5632, 1792), dtype=torch.bfloat16)
        t_gw = torch.zeros((64, 5632), dtype=torch.bfloat16)
        t_dw = torch.zeros((1536, 5632), dtype=torch.bfloat16)
        t_w1 = torch.zeros((1,), dtype=torch.uint8)

        # Reject grid_ctas < ep_parts (ep_parts=4, active_sms=2, bpsm=1 -> grid_ctas=2 < 4).
        state["sms"] = 2
        with pytest.raises(ValueError, match="ep_parts"):
            runner(
                shortcut_in=t_in,
                ffn_in=t_in,
                gate_w=t_gw,
                down_w=t_dw,
                routed_norm_w=t_rnw,
                up_w=t_up,
                w1_rp=t_w1,
                w1_sfb=t_w1,
                alpha1=t_w1,
                w2_rp=t_w1,
                w2_sfb=t_w1,
                alpha2=t_w1,
                sh_w1=t_sh1,
                sh_w2=t_sh2,
                out1=t_in,
                scratch=dummy_s,
            )

        # Valid active SM count records capture floor cleanly.
        state["sms"] = 188
        launched.clear()
        with track_capture_min_compute_sms() as tracker:
            runner(
                shortcut_in=t_in,
                ffn_in=t_in,
                gate_w=t_gw,
                down_w=t_dw,
                routed_norm_w=t_rnw,
                up_w=t_up,
                w1_rp=t_w1,
                w1_sfb=t_w1,
                alpha1=t_w1,
                w2_rp=t_w1,
                w2_sfb=t_w1,
                alpha2=t_w1,
                sh_w1=t_sh1,
                sh_w2=t_sh2,
                out1=t_in,
                scratch=dummy_s,
            )
        assert tracker["min_compute_sms"] == 188
        assert len(launched) == 1
    finally:
        moe_mod.compile_mistral5_moe_decode.cache_clear()


class _nullctx:
    def __enter__(self):
        return None

    def __exit__(self, *_a):
        return False


def test_cpu_mistral5_fail_closed_flags_bank_geometry_and_shapes(
    monkeypatch: pytest.MonkeyPatch,
):
    """Verify all five compile_mistral5_* wrappers fail closed on missing active optional
    tensors, bad world_size>1 bank geometry, and malformed primary inputs/outputs."""
    _mock_active_sms(monkeypatch, initial=188)
    launched: list[str] = []

    def _fake_run_compiled(fn, _args):
        launched.append(str(fn))

    # --- 1. compile_mistral5_gdp_wo_ar_decode ---
    monkeypatch.setattr(gdp_mod, "run_compiled", _fake_run_compiled)
    monkeypatch.setattr(gdp_mod, "cuda_device_context", lambda _d: _nullctx())
    monkeypatch.setattr(
        gdp_mod, "cuda_stream_from_int_or_current", lambda s, _d=None: s
    )
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _d=None: 0)

    gdp_k = gdp_mod.Mistral5GdpWoArWideResKernel(
        hidden_size=5632,
        output_dim=640,
        world_size=2,
        max_tokens=32,
        transport="rsag",
        input_is_mxfp8=True,
        has_read2=True,
        emit_next_mxfp8=True,
    )
    gdp_l = gdp_k.scratch_layout()
    monkeypatch.setattr(
        gdp_mod,
        "_compile_mistral5_gdp_wo_ar_cubin",
        lambda **_kw: gdp_mod._CompiledMistral5GdpWoArBundle("gdp", gdp_k, gdp_l, 3),
    )
    gdp_mod.compile_mistral5_gdp_wo_ar_decode.cache_clear()
    try:
        runner = gdp_mod.compile_mistral5_gdp_wo_ar_decode(
            0,
            hidden_size=5632,
            output_dim=640,
            world_size=2,
            max_tokens=32,
            transport="rsag",
            input_is_mxfp8=True,
            has_read2=True,
            emit_next_mxfp8=True,
        )
        rows = 4
        rs_p, bank_p = tile_ar_required_packs(
            rows, 5632, two_shot=True, tile_cols=TILE_COLS_128
        )
        base = dict(
            gated=torch.zeros((rows, 640), dtype=torch.uint8),
            gated_sf=torch.zeros((rows, 640 // 32), dtype=torch.uint8),
            wo_w=torch.zeros((5632, 640), dtype=torch.uint8),
            wo_s=torch.zeros((5632, 20), dtype=torch.uint8),
            wo_local_out=torch.zeros((rows, 5632), dtype=torch.bfloat16),
            num_tokens=torch.tensor([rows], dtype=torch.int32),
            out1=torch.zeros((rows, 5632), dtype=torch.bfloat16),
            streams=torch.zeros((rows, 3, 5632), dtype=torch.bfloat16),
            write_logit=torch.zeros((3,), dtype=torch.float32),
            retention_logit=torch.zeros((3,), dtype=torch.float32),
            read_logit1=torch.zeros((3,), dtype=torch.float32),
            norm_w1=torch.ones((5632,), dtype=torch.bfloat16),
            read_logit2=torch.zeros((3,), dtype=torch.float32),
            norm_w2=torch.ones((5632,), dtype=torch.bfloat16),
            out2=torch.zeros((rows, 5632), dtype=torch.bfloat16),
            out1_fp8=torch.zeros((rows, 5632), dtype=torch.uint8),
            out1_sf_rows=torch.zeros((rows, 5632 // 32), dtype=torch.uint8),
            out1_sf_mma=torch.zeros((128, 5632 // 32), dtype=torch.uint8),
            scratch=torch.zeros((gdp_l.total_bytes,), dtype=torch.uint8),
            peer_table_address=0x1000,
            signal_table_address=0x2000,
            shard_packs=gdp_k.num_banks * bank_p,
            region_packs=gdp_k.num_banks * bank_p * 2,
            bank_stride_packs=bank_p,
            ag_off_packs=rs_p,
        )
        # Missing active optional tensors fail closed (never alias scratch!).
        for drop_key, match in (
            ("gated_sf", "gated_sf"),
            ("streams", "M5_GDP_EPILOGUE_WIDE_RES_3STREAM"),
            ("out2", "has_read2=True"),
            ("out1_fp8", "emit_next_mxfp8=True"),
        ):
            bad = dict(base)
            bad[drop_key] = None
            with pytest.raises(ValueError, match=match):
                runner(**bad)
        # Missing / invalid world_size>1 bank geometry fails closed.
        with pytest.raises(ValueError, match="shard_packs"):
            runner(**{**base, "shard_packs": 0})
        with pytest.raises(ValueError, match="bank geometry"):
            runner(**{**base, "bank_stride_packs": bank_p - 1})
        with pytest.raises(ValueError, match="ag_off_packs"):
            runner(**{**base, "ag_off_packs": rs_p - 1})
        # Bad dtype / non-contiguous / wrong-shape primary output fails closed.
        with pytest.raises(ValueError, match="out1"):
            runner(**{**base, "out1": torch.zeros((rows, 5632), dtype=torch.float16)})
        with pytest.raises(ValueError, match="out1"):
            runner(
                **{
                    **base,
                    "out1": torch.zeros((5632, rows), dtype=torch.bfloat16).T,
                }
            )
        # Full valid call launches cleanly.
        launched.clear()
        runner(**base)
        assert len(launched) == 1
    finally:
        gdp_mod.compile_mistral5_gdp_wo_ar_decode.cache_clear()

    # --- 2. compile_mistral5_finish_combine_decode (MidM TP=2 rsag rows=17!) ---
    monkeypatch.setattr(finish_mod, "run_compiled", _fake_run_compiled)
    monkeypatch.setattr(finish_mod, "cuda_device_context", lambda _d: _nullctx())
    monkeypatch.setattr(
        finish_mod, "cuda_stream_from_int_or_current", lambda s, _d=None: s
    )
    fin_k = finish_mod.Mistral5FinishCombineKernel(
        hidden_size=5632,
        latent_dim=2048,
        shared_inter=1792,
        world_size=2,
        max_tokens=32,
        latent_transport="rsag",
        mlp_transport="rsag",
        fuse_shared=True,
        absorb_mwr=False,
        has_read2=True,
        emit_next_mxfp8=True,
    )
    fin_l = fin_k.scratch_layout()
    monkeypatch.setattr(
        finish_mod,
        "_compile_mistral5_finish_cubin",
        lambda **_kw: finish_mod._CompiledMistral5FinishBundle("fin", fin_k, fin_l, 3),
    )
    finish_mod.compile_mistral5_finish_combine_decode.cache_clear()
    try:
        runner = finish_mod.compile_mistral5_finish_combine_decode(
            0,
            hidden_size=5632,
            latent_dim=2048,
            shared_inter=1792,
            world_size=2,
            max_tokens=32,
            latent_transport="rsag",
            mlp_transport="rsag",
            fuse_shared=True,
            has_read2=True,
            emit_next_mxfp8=True,
        )
        rows = 17
        rs_p, bank_p = tile_ar_required_packs(
            rows, 5632, two_shot=True, tile_cols=TILE_COLS_128
        )
        base_f = dict(
            local_latent=torch.zeros((rows, 2048), dtype=torch.bfloat16),
            routed_norm_w=torch.ones((2048,), dtype=torch.bfloat16),
            up_w=torch.zeros((5632, 1024), dtype=torch.bfloat16),
            out1=torch.zeros((rows, 5632), dtype=torch.bfloat16),
            ffn_in=torch.zeros((rows, 5632), dtype=torch.bfloat16),
            sh_w1=torch.zeros((1792, 5632), dtype=torch.bfloat16),
            sh_w2=torch.zeros((5632, 1792), dtype=torch.bfloat16),
            valid_or_pos=torch.tensor([rows], dtype=torch.int32),
            streams_or_resid=torch.zeros((rows, 3, 5632), dtype=torch.bfloat16),
            write_logit=torch.zeros((3,), dtype=torch.float32),
            retention_logit=torch.zeros((3,), dtype=torch.float32),
            read_logit1=torch.zeros((3,), dtype=torch.float32),
            norm_w1=torch.ones((5632,), dtype=torch.bfloat16),
            read_logit2=torch.zeros((3,), dtype=torch.float32),
            norm_w2=torch.ones((5632,), dtype=torch.bfloat16),
            out2=torch.zeros((rows, 5632), dtype=torch.bfloat16),
            out1_fp8=torch.zeros((rows, 5632), dtype=torch.uint8),
            out1_sf_rows=torch.zeros((rows, 5632 // 32), dtype=torch.uint8),
            out1_sf_mma=torch.zeros((128, 5632 // 32), dtype=torch.uint8),
            scratch=torch.zeros((fin_l.total_bytes,), dtype=torch.uint8),
            peer_table_address=0x1000,
            signal_table_address=0x2000,
            shard_packs=fin_k.num_banks * bank_p,
            region_packs=fin_k.num_banks * bank_p * 2,
            bank_stride_packs=bank_p,
            ag_off_packs=rs_p,
        )
        for drop_key, match in (
            ("sh_w1", "fuse_shared=True"),
            ("ffn_in", "ffn_in"),
            ("valid_or_pos", "valid_or_pos"),
            ("streams_or_resid", "M5_EPILOGUE_WIDE_RES_3STREAM"),
            ("out2", "has_read2=True"),
            ("out1_fp8", "emit_next_mxfp8=True"),
        ):
            bad = dict(base_f)
            bad[drop_key] = None
            with pytest.raises(ValueError, match=match):
                runner(**bad)
        with pytest.raises(ValueError, match="bank geometry"):
            runner(**{**base_f, "bank_stride_packs": 0})
        with pytest.raises(ValueError, match="ag_off_packs"):
            runner(**{**base_f, "ag_off_packs": 0})
        with pytest.raises(ValueError, match="up_w"):
            runner(**{**base_f, "up_w": torch.zeros((5632, 512), dtype=torch.bfloat16)})
        launched.clear()
        runner(**base_f)
        assert len(launched) == 1
    finally:
        finish_mod.compile_mistral5_finish_combine_decode.cache_clear()

    # --- 3 & 4. compile_mistral5_routed_local_decode & compile_mistral5_sparse_routed_local_decode ---
    monkeypatch.setattr(routed_mod, "run_compiled", _fake_run_compiled)
    monkeypatch.setattr(routed_mod, "cuda_stream_from_int_or_current", lambda s: s)
    monkeypatch.setattr(routed_mod, "get_active_sm_count", lambda _d: 188)
    rt_l = routed_mod.compute_mistral5_routed_scratch_layout(
        max_tokens=4, latent_dim=256, inter_local=256, experts=16, top_k=4
    )
    monkeypatch.setattr(
        routed_mod,
        "_compile_mistral5_routed_cubin",
        lambda **_kw: routed_mod._CompiledMistral5RoutedBundle(
            is_tiny=True,
            layout=rt_l,
            measured_bpsm=3,
            resolved_pack="canonical_presplit",
            programs={"gd": "gd", "topk": "tk", "fc1": "f1", "fc2": "f2"},
        ),
    )
    routed_mod.compile_mistral5_routed_local_decode.cache_clear()
    try:
        runner = routed_mod.compile_mistral5_routed_local_decode(
            0,
            hidden_size=512,
            latent_dim=256,
            inter_local=256,
            experts=16,
            top_k=4,
            max_tokens=4,
            has_bias=True,
            active_mode=moe_mod.M5_ACTIVE_VALID_TOKENS_I32,
        )
        base_r = dict(
            shortcut_in=torch.zeros((2, 512), dtype=torch.bfloat16),
            gate_w=torch.zeros((16, 512), dtype=torch.bfloat16),
            down_w=torch.zeros((256, 512), dtype=torch.bfloat16),
            w1_rp=torch.zeros((16,), dtype=torch.uint32),
            w1_sfb=torch.zeros((16,), dtype=torch.uint8),
            alpha1=torch.ones((16,), dtype=torch.float32),
            w2_rp=torch.zeros((16,), dtype=torch.uint32),
            w2_sfb=torch.zeros((16,), dtype=torch.uint8),
            alpha2=torch.ones((16,), dtype=torch.float32),
            out_latent=torch.zeros((2, 256), dtype=torch.bfloat16),
            scratch=torch.zeros((rt_l.total_bytes,), dtype=torch.uint8),
            router_biases=torch.zeros((16,), dtype=torch.float32),
            valid_or_pos=torch.tensor([2], dtype=torch.int32),
        )
        with pytest.raises(ValueError, match="router_biases"):
            runner(**{**base_r, "router_biases": None})
        with pytest.raises(ValueError, match="valid_or_pos"):
            runner(**{**base_r, "valid_or_pos": None})
        with pytest.raises(ValueError, match="out_latent"):
            runner(
                **{**base_r, "out_latent": torch.zeros((2, 128), dtype=torch.bfloat16)}
            )
        launched.clear()
        runner(**base_r)
        assert len(launched) == 4
    finally:
        routed_mod.compile_mistral5_routed_local_decode.cache_clear()

    monkeypatch.setattr(routed_sp_mod, "run_compiled", _fake_run_compiled)
    monkeypatch.setattr(routed_sp_mod, "cuda_stream_from_int_or_current", lambda s: s)
    monkeypatch.setattr(routed_sp_mod, "get_active_sm_count", lambda _d: 188)
    sp_l = routed_sp_mod.compute_mistral5_sparse_routed_scratch_layout(
        max_tokens=4, latent_dim=256, inter_local=256, experts=16, top_k=4
    )
    monkeypatch.setattr(
        routed_sp_mod,
        "_compile_mistral5_sparse_routed_cubin",
        lambda **_kw: routed_sp_mod._CompiledMistral5SparseRoutedBundle(
            is_tiny=True,
            layout=sp_l,
            measured_bpsm=3,
            resolved_pack="canonical_presplit",
            w2_format=compact_mod.W2_COMPACT_E4M1,
            programs={"gd": "gd", "topk": "tk", "fc1": "f1", "fc2": "f2"},
        ),
    )
    routed_sp_mod.compile_mistral5_sparse_routed_local_decode.cache_clear()
    try:
        runner = routed_sp_mod.compile_mistral5_sparse_routed_local_decode(
            0,
            hidden_size=512,
            latent_dim=256,
            inter_local=256,
            experts=16,
            top_k=4,
            max_tokens=4,
            has_bias=True,
            active_mode=moe_mod.M5_ACTIVE_VALID_TOKENS_I32,
        )
        base_sr = dict(
            shortcut_in=torch.zeros((2, 512), dtype=torch.bfloat16),
            gate_w=torch.zeros((16, 512), dtype=torch.bfloat16),
            down_w=torch.zeros((256, 512), dtype=torch.bfloat16),
            w1_rp=torch.zeros((16,), dtype=torch.uint32),
            w1_csf=torch.zeros((64,), dtype=torch.uint8),
            w1_csf_codes_off=0,
            w1_csf_pb_off=0,
            w1_csf_off_off=0,
            w1_csf_rec_off=0,
            alpha1=torch.ones((16,), dtype=torch.float32),
            expert_n128_off=torch.zeros((16,), dtype=torch.int32),
            expert_k_live=torch.zeros((16,), dtype=torch.int32),
            expert_k_off=torch.zeros((16,), dtype=torch.int32),
            w2_t=torch.zeros((16,), dtype=torch.uint32),
            w2_s_row=torch.zeros((16,), dtype=torch.uint8),
            alpha2=torch.ones((16,), dtype=torch.float32),
            out_latent=torch.zeros((2, 256), dtype=torch.bfloat16),
            scratch=torch.zeros((sp_l.total_bytes,), dtype=torch.uint8),
            router_biases=torch.zeros((16,), dtype=torch.float32),
            valid_or_pos=torch.tensor([2], dtype=torch.int32),
        )
        with pytest.raises(ValueError, match="router_biases"):
            runner(**{**base_sr, "router_biases": None})
        with pytest.raises(ValueError, match="valid_or_pos"):
            runner(**{**base_sr, "valid_or_pos": None})
        with pytest.raises(ValueError, match="shortcut_in"):
            runner(
                **{
                    **base_sr,
                    "shortcut_in": torch.zeros((2, 512), dtype=torch.float32),
                }
            )
        launched.clear()
        runner(**base_sr)
        assert len(launched) == 4
    finally:
        routed_sp_mod.compile_mistral5_sparse_routed_local_decode.cache_clear()

    # --- 5. compile_mistral5_sparse_prefill_experts ---
    monkeypatch.setattr(prefill_sp_mod, "run_compiled", _fake_run_compiled)
    monkeypatch.setattr(prefill_sp_mod, "cuda_stream_from_int_or_current", lambda s: s)
    pf_l = prefill_sp_mod.compute_mistral5_sparse_prefill_scratch_layout(
        max_tokens=16, latent_dim=256, inter_local=256, experts=16, top_k=4
    )
    monkeypatch.setattr(
        prefill_sp_mod,
        "_compile_mistral5_sparse_prefill_cubin",
        lambda **_kw: prefill_sp_mod._CompiledMistral5SparsePrefillBundle(
            layout=pf_l,
            resolved_pack="canonical_presplit",
            w2_format=compact_mod.W2_COMPACT_E4M1,
            programs={
                "qz": "qz",
                "hist": "h",
                "bkt": "b",
                "scat": "s",
                "fc1": "f1",
                "fc2": "f2",
            },
        ),
    )
    prefill_sp_mod.compile_mistral5_sparse_prefill_experts.cache_clear()
    try:
        runner = prefill_sp_mod.compile_mistral5_sparse_prefill_experts(
            0,
            latent_dim=256,
            inter_local=256,
            experts=16,
            top_k=4,
            max_tokens=16,
        )
        base_pf = dict(
            latent_bf16=torch.zeros((8, 256), dtype=torch.bfloat16),
            topk_ids=torch.zeros((8, 4), dtype=torch.int32),
            topk_weights=torch.ones((8, 4), dtype=torch.float32),
            w1_rp=torch.zeros((16,), dtype=torch.uint32),
            w1_csf=torch.zeros((64,), dtype=torch.uint8),
            w1_csf_codes_off=0,
            w1_csf_pb_off=0,
            w1_csf_off_off=0,
            w1_csf_rec_off=0,
            alpha1=torch.ones((16,), dtype=torch.float32),
            expert_n128_off=torch.zeros((16,), dtype=torch.int32),
            expert_k_live=torch.zeros((16,), dtype=torch.int32),
            expert_k_off=torch.zeros((16,), dtype=torch.int32),
            w2_t=torch.zeros((16,), dtype=torch.uint32),
            w2_s_row=torch.zeros((16,), dtype=torch.uint8),
            alpha2=torch.ones((16,), dtype=torch.float32),
            out_latent=torch.zeros((8, 256), dtype=torch.bfloat16),
            work_scratch=torch.zeros((pf_l.work_bytes,), dtype=torch.uint8),
        )
        with pytest.raises(ValueError, match="topk_ids"):
            runner(**{**base_pf, "topk_ids": torch.zeros((8, 4), dtype=torch.int64)})
        with pytest.raises(ValueError, match="out_latent"):
            runner(
                **{**base_pf, "out_latent": torch.zeros((4, 256), dtype=torch.bfloat16)}
            )
        launched.clear()
        runner(**base_pf)
        assert len(launched) == 6
    finally:
        prefill_sp_mod.compile_mistral5_sparse_prefill_experts.cache_clear()


def test_cpu_compact_moe_validation():
    w1 = torch.zeros((4, 128, 64), dtype=torch.uint8)
    s1 = torch.full((4, 128, 4), 127, dtype=torch.uint8)
    w2 = torch.zeros((4, 128, 64), dtype=torch.uint8)
    s2 = torch.full((4, 128, 4), 127, dtype=torch.uint8)
    a1 = torch.ones((4,), dtype=torch.float32)
    a2 = torch.ones((4,), dtype=torch.float32)
    with pytest.raises(ValueError, match="CUDA"):
        compact_mod.pack_mistral5_compact_moe(w1, s1, w2, s2, a1, a2)


def test_cuda_pack_mistral5_compact_moe_roundtrip_and_auto_dynamic_range():
    _require_sm120(1)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    gen = torch.Generator(device=device).manual_seed(2026)

    experts, inter_local, latent_dim = 8, 256, 256
    w1 = torch.randint(
        0,
        256,
        (experts, inter_local, latent_dim // 2),
        dtype=torch.uint8,
        generator=gen,
        device=device,
    )
    s1 = torch.randint(
        120,
        134,
        (experts, inter_local, latent_dim // 32),
        dtype=torch.uint8,
        generator=gen,
        device=device,
    )
    w2 = torch.randint(
        0,
        256,
        (experts, latent_dim, inter_local // 2),
        dtype=torch.uint8,
        generator=gen,
        device=device,
    )
    # Narrow exponent range (span <= 6, peak <= 130) -> bit-exact in both E4M1 and E3M1.
    s2_narrow = torch.randint(
        125,
        129,
        (experts, latent_dim, inter_local // 32),
        dtype=torch.uint8,
        generator=gen,
        device=device,
    )
    a1 = torch.ones((experts,), dtype=torch.float32, device=device)
    a2 = torch.ones((experts,), dtype=torch.float32, device=device)

    # 1. With dead_frac = 0 and narrow dynamic range, AUTO picks E3M1 bit-exact!
    packed_auto_e3 = compact_mod.pack_mistral5_compact_moe(
        w1,
        s1,
        w2,
        s2_narrow,
        a1,
        a2,
        w2_format=compact_mod.W2_COMPACT_AUTO,
        strict=True,
    )
    assert packed_auto_e3.w2_format == compact_mod.W2_COMPACT_E3M1
    assert packed_auto_e3.w2_underflow_count == 0
    assert packed_auto_e3.w2_overflow_count == 0
    for e in range(experts):
        ref_w2 = _dequant_mxfp4(w2[e], s2_narrow[e])
        got_w2 = compact_mod.unpack_w2_compact_to_f32(
            packed_auto_e3.w2_t,
            packed_auto_e3.w2_s_row,
            packed_auto_e3.expert_k_off,
            e,
            w2_format=packed_auto_e3.w2_format,
            latent_dim=latent_dim,
        )
        assert torch.equal(got_w2, ref_w2)

    # 2. Wide row exponent span (10 octaves, still dead_frac=0) forces AUTO to fall back to E4M1 bit-exact!
    s2_wide = s2_narrow.clone()
    s2_wide[0, 0, 0] = 120
    s2_wide[0, 0, 1] = (
        131  # span >= 11 octaves > 7, still <= 14 -> exact in E4M1, underflows in E3M1
    )
    w2_wide = w2.clone()
    w2_wide[0, 0, 0] = 0x22  # nonzero mag=2 (exp=0) at block 0
    w2_wide[0, 0, 16] = 0x22  # nonzero mag=2 (exp=0) at block 1
    packed_auto_e4 = compact_mod.pack_mistral5_compact_moe(
        w1,
        s1,
        w2_wide,
        s2_wide,
        a1,
        a2,
        w2_format=compact_mod.W2_COMPACT_AUTO,
        strict=True,
    )
    assert packed_auto_e4.w2_format == compact_mod.W2_COMPACT_E4M1
    assert packed_auto_e4.w2_underflow_count == 0
    assert packed_auto_e4.w2_overflow_count == 0
    ref_w2_0 = _dequant_mxfp4(w2_wide[0], s2_wide[0])
    got_w2_0 = compact_mod.unpack_w2_compact_to_f32(
        packed_auto_e4.w2_t,
        packed_auto_e4.w2_s_row,
        packed_auto_e4.expert_k_off,
        0,
        w2_format=packed_auto_e4.w2_format,
        latent_dim=latent_dim,
    )
    assert torch.equal(got_w2_0, ref_w2_0)

    # 3. Explicit E3M1 on wide-span or e_max > 254 warns and reports exact counts, and fails under strict=True.
    s2_over = s2_wide.clone()
    s2_over[1, 0, 0] = 254
    w2_over = w2_wide.clone()
    w2_over[1, 0, 0] = 0x66  # mag=6 -> exp=+2 -> ew = 256 > 254 -> E3M1 overflow!
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        packed_e3_warn = compact_mod.pack_mistral5_compact_moe(
            w1, s1, w2_over, s2_over, a1, a2, w2_format=compact_mod.W2_COMPACT_E3M1
        )
    assert packed_e3_warn.w2_underflow_count > 0
    assert packed_e3_warn.w2_overflow_count > 0
    assert any(issubclass(w.category, RuntimeWarning) for w in caught)
    with pytest.raises(ValueError, match="out-of-range W2 exponents"):
        compact_mod.pack_mistral5_compact_moe(
            w1,
            s1,
            w2_over,
            s2_over,
            a1,
            a2,
            w2_format=compact_mod.W2_COMPACT_E3M1,
            strict=True,
        )

    # 4. Dead-column pruning reduces total_k_live and matches dequantized live columns bit-exact.
    w2_pruned = w2.clone()
    w2_pruned[:, :, :32] = 0  # kill first 64 columns (25% dead -> AUTO chooses E4M1)
    packed_pruned = compact_mod.pack_mistral5_compact_moe(
        w1,
        s1,
        w2_pruned,
        s2_narrow,
        a1,
        a2,
        w2_format=compact_mod.W2_COMPACT_AUTO,
        strict=True,
    )
    assert packed_pruned.w2_format == compact_mod.W2_COMPACT_E4M1
    assert packed_pruned.total_k_live == experts * (inter_local - 64)
    assert abs(packed_pruned.dead_frac - 0.25) < 1e-6


@pytest.mark.parametrize(
    "w2_format", [compact_mod.W2_COMPACT_E4M1, compact_mod.W2_COMPACT_E3M1]
)
def test_cuda_mistral5_compact_sparse_decode_and_prefill_parity(w2_format: str):
    _require_sm120(1)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    gen = torch.Generator(device=device).manual_seed(31415)

    hidden_size, latent_dim, inter_local, experts, top_k = 512, 512, 512, 32, 4
    w1 = torch.randint(
        0,
        256,
        (experts, inter_local, latent_dim // 2),
        dtype=torch.uint8,
        generator=gen,
        device=device,
    )
    s1 = torch.randint(
        125,
        128,
        (experts, inter_local, latent_dim // 32),
        dtype=torch.uint8,
        generator=gen,
        device=device,
    )
    w2 = torch.randint(
        0,
        256,
        (experts, latent_dim, inter_local // 2),
        dtype=torch.uint8,
        generator=gen,
        device=device,
    )
    # Zero out 25% of W2 columns to test dead-column pruning + jagged compaction end-to-end.
    w2[:, :, : inter_local // 8] = 0
    s2 = torch.randint(
        125,
        128,
        (experts, latent_dim, inter_local // 32),
        dtype=torch.uint8,
        generator=gen,
        device=device,
    )
    a1 = torch.full((experts,), 0.05, dtype=torch.float32, device=device)
    a2 = torch.full((experts,), 0.05, dtype=torch.float32, device=device)

    packed = compact_mod.pack_mistral5_compact_moe(
        w1, s1, w2, s2, a1, a2, w2_format=w2_format, strict=True
    )

    # Pre-dequantize logical weights once for exact FP32 reference.
    w1_f32 = _dequant_mxfp4(w1, s1) * a1.view(experts, 1, 1)  # [E, I, L]
    w2_f32 = _dequant_mxfp4(w2, s2) * a2.view(experts, 1, 1)  # [E, L, I]

    # --- 1. Compact-Sparse Decode: Tiny (M=2) and Mid (M=16) ---
    gate_w = (
        torch.randn((experts, hidden_size), generator=gen, device=device) * 0.1
    ).to(torch.bfloat16)
    down_w = (
        torch.randn((latent_dim, hidden_size), generator=gen, device=device) * 0.05
    ).to(torch.bfloat16)
    router_biases = torch.randn((experts,), generator=gen, device=device) * 0.05

    for max_tokens, rows in ((4, 2), (16, 12)):
        runner = routed_sp_mod.compile_mistral5_sparse_routed_local_decode(
            0,
            hidden_size=hidden_size,
            latent_dim=latent_dim,
            inter_local=inter_local,
            experts=experts,
            top_k=top_k,
            max_tokens=max_tokens,
            w2_format=w2_format,
            has_bias=True,
            bias_is_bf16=False,
            bias_in_logit_space=True,
            active_mode=moe_mod.M5_ACTIVE_ALL,
        )
        shortcut_in = (
            torch.randn((rows, hidden_size), generator=gen, device=device) * 0.3
        ).to(torch.bfloat16)
        out_lat = torch.empty((rows, latent_dim), dtype=torch.bfloat16, device=device)
        scratch = torch.zeros(
            (runner.layout.total_bytes,), dtype=torch.uint8, device=device
        )
        runner(
            shortcut_in=shortcut_in,
            gate_w=gate_w,
            down_w=down_w,
            w1_rp=packed.w1_rp,
            w1_csf=packed.w1_csf_storage,
            w1_csf_codes_off=packed.w1_csf_codes_off,
            w1_csf_pb_off=packed.w1_csf_pb_off,
            w1_csf_off_off=packed.w1_csf_off_off,
            w1_csf_rec_off=packed.w1_csf_rec_off,
            alpha1=packed.alpha1,
            expert_n128_off=packed.expert_n128_off,
            expert_k_live=packed.expert_k_live,
            expert_k_off=packed.expert_k_off,
            w2_t=packed.w2_t,
            w2_s_row=packed.w2_s_row,
            alpha2=packed.alpha2,
            out_latent=out_lat,
            scratch=scratch,
            router_biases=router_biases,
            routed_scale=2.0,
            clamp_scale=16.0,
        )
        torch.cuda.synchronize(device)
        assert torch.isfinite(out_lat).all()

        # Reference routed MoE.
        logits = shortcut_in.float() @ gate_w.float().T
        scores = torch.sigmoid(logits)
        topk_idx = torch.topk(
            logits + router_biases.unsqueeze(0), k=top_k, dim=-1
        ).indices
        sel_sc = scores.gather(1, topk_idx)
        wts = (sel_sc / sel_sc.sum(dim=-1, keepdim=True)) * 2.0
        lat = (shortcut_in.float() @ down_w.float().T).to(torch.bfloat16).float()
        ref = torch.zeros((rows, latent_dim), dtype=torch.float32, device=device)
        for r in range(rows):
            for k in range(top_k):
                e = int(topk_idx[r, k].item())
                h1 = _clamped_relu2_ref(lat[r] @ w1_f32[e].T, 16.0)
                ref[r] += wts[r, k] * (h1 @ w2_f32[e].T)
        cos = torch.nn.functional.cosine_similarity(
            out_lat.float().reshape(-1), ref.reshape(-1), dim=0
        ).item()
        assert cos > 0.995, (
            f"compact sparse decode ({w2_format}, M={rows}) cosine={cos:.6f}"
        )

    # --- 2. Compact-Sparse Prefill (M=128) ---
    pf_rows = 128
    pf_runner = prefill_sp_mod.compile_mistral5_sparse_prefill_experts(
        0,
        latent_dim=latent_dim,
        inter_local=inter_local,
        experts=experts,
        top_k=top_k,
        max_tokens=pf_rows,
        w2_format=w2_format,
    )
    lat_in = (
        torch.randn((pf_rows, latent_dim), generator=gen, device=device) * 0.3
    ).to(torch.bfloat16)
    pf_logits = torch.randn((pf_rows, experts), generator=gen, device=device)
    pf_topk_ids = (
        torch.topk(pf_logits, k=top_k, dim=-1).indices.to(torch.int32).contiguous()
    )
    pf_topk_wts = (
        torch.softmax(pf_logits.gather(1, pf_topk_ids.long()), dim=-1)
        .to(torch.float32)
        .contiguous()
    )
    pf_out = torch.empty((pf_rows, latent_dim), dtype=torch.bfloat16, device=device)
    pf_work = torch.empty(
        (pf_runner.layout.work_bytes,), dtype=torch.uint8, device=device
    )
    pf_runner(
        latent_bf16=lat_in,
        topk_ids=pf_topk_ids,
        topk_weights=pf_topk_wts,
        w1_rp=packed.w1_rp,
        w1_csf=packed.w1_csf_storage,
        w1_csf_codes_off=packed.w1_csf_codes_off,
        w1_csf_pb_off=packed.w1_csf_pb_off,
        w1_csf_off_off=packed.w1_csf_off_off,
        w1_csf_rec_off=packed.w1_csf_rec_off,
        alpha1=packed.alpha1,
        expert_n128_off=packed.expert_n128_off,
        expert_k_live=packed.expert_k_live,
        expert_k_off=packed.expert_k_off,
        w2_t=packed.w2_t,
        w2_s_row=packed.w2_s_row,
        alpha2=packed.alpha2,
        out_latent=pf_out,
        work_scratch=pf_work,
        clamp_scale=16.0,
    )
    torch.cuda.synchronize(device)
    assert torch.isfinite(pf_out).all()

    pf_ref = torch.zeros((pf_rows, latent_dim), dtype=torch.float32, device=device)
    for r in range(pf_rows):
        for k in range(top_k):
            e = int(pf_topk_ids[r, k].item())
            h1 = _clamped_relu2_ref(lat_in[r].float() @ w1_f32[e].T, 16.0)
            pf_ref[r] += pf_topk_wts[r, k] * (h1 @ w2_f32[e].T)
    cos_pf = torch.nn.functional.cosine_similarity(
        pf_out.float().reshape(-1), pf_ref.reshape(-1), dim=0
    ).item()
    assert cos_pf > 0.995, f"compact sparse prefill ({w2_format}) cosine={cos_pf:.6f}"


def test_cuda_mistral5_gdp_and_finish_tp1_parity():
    _require_sm120(1)
    from b12x.quantization import mxfp8

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    gen = torch.Generator(device=device).manual_seed(777)

    hidden_size, output_dim, latent_dim, shared_inter = 5632, 640, 1536, 1792
    rows = 4

    # --- 1. Mistral5GdpWoArWideResKernel TP=1 (OUTPUT_ONLY) ---
    wo_bf16 = (
        torch.randn((hidden_size, output_dim), generator=gen, device=device) * 0.05
    ).to(torch.bfloat16)
    wo_q = mxfp8.quantize_mxfp8_rows_torch(wo_bf16)
    wo_w = wo_q.values.contiguous()
    wo_s = mxfp8.dense_scale_storage(wo_q.scale_mma).contiguous()
    gated = (torch.randn((rows, output_dim), generator=gen, device=device) * 0.3).to(
        torch.bfloat16
    )
    wo_local = torch.empty((rows, hidden_size), dtype=torch.bfloat16, device=device)
    out_gdp = torch.empty((rows, hidden_size), dtype=torch.bfloat16, device=device)
    ntok = torch.tensor([rows], dtype=torch.int32, device=device)

    gdp_runner = gdp_mod.compile_mistral5_gdp_wo_ar_decode(
        0,
        hidden_size=hidden_size,
        output_dim=output_dim,
        world_size=1,
        rank=0,
        max_tokens=8,
        epilogue_mode=gdp_mod.M5_GDP_EPILOGUE_OUTPUT_ONLY,
    )
    gdp_scratch = gdp_mod.init_mistral5_gdp_wo_ar_scratch(device, gdp_runner.layout)
    gdp_runner(
        gated=gated,
        wo_w=wo_w,
        wo_s=wo_s,
        wo_local_out=wo_local,
        num_tokens=ntok,
        scratch=gdp_scratch,
        out1=out_gdp,
    )
    torch.cuda.synchronize(device)
    wo_deq = mxfp8.dequantize_mxfp8_rows_torch(wo_q.values, wo_q.scale_rows)
    ref_gdp = gated.float() @ wo_deq.float().T
    cos_gdp = torch.nn.functional.cosine_similarity(
        out_gdp.float().reshape(-1), ref_gdp.reshape(-1), dim=0
    ).item()
    assert cos_gdp > 0.999, f"GDP WoAr TP=1 cosine={cos_gdp:.6f}"

    # --- 2. Mistral5FinishCombine TP=1 (2-kernel non-fused & 2-kernel fused-shared) ---
    local_lat = (
        torch.randn((rows, latent_dim), generator=gen, device=device) * 0.3
    ).to(torch.bfloat16)
    rnw = (torch.randn((latent_dim,), generator=gen, device=device) * 0.2 + 1.0).to(
        torch.bfloat16
    )
    up_w = (
        torch.randn((hidden_size, latent_dim), generator=gen, device=device) * 0.03
    ).to(torch.bfloat16)
    shared_local = (
        torch.randn((rows, hidden_size), generator=gen, device=device) * 0.2
    ).to(torch.bfloat16)
    valid = torch.tensor([rows], dtype=torch.int32, device=device)

    fin_runner = finish_mod.compile_mistral5_finish_combine_decode(
        0,
        hidden_size=hidden_size,
        latent_dim=latent_dim,
        shared_inter=shared_inter,
        world_size=1,
        rank=0,
        max_tokens=8,
        fuse_shared=False,
        epilogue_mode=moe_mod.M5_EPILOGUE_COMBINED_ONLY,
        active_mode=moe_mod.M5_ACTIVE_VALID_TOKENS_I32,
    )
    fin_scratch = finish_mod.init_mistral5_finish_scratch(device, fin_runner.layout)
    out_fin = torch.empty((rows, hidden_size), dtype=torch.bfloat16, device=device)
    fin_runner(
        local_latent=local_lat,
        routed_norm_w=rnw,
        up_w=up_w,
        shared_local=shared_local,
        valid_or_pos=valid,
        out1=out_fin,
        scratch=fin_scratch,
        norm_eps=1e-5,
    )
    torch.cuda.synchronize(device)
    x_f = local_lat.float()
    normed = (
        x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * rnw.float()
    ).to(torch.bfloat16)
    ref_fin = (normed.float() @ up_w.float().T + shared_local.float()).to(
        torch.bfloat16
    )
    cos_fin = torch.nn.functional.cosine_similarity(
        out_fin.float().reshape(-1), ref_fin.float().reshape(-1), dim=0
    ).item()
    assert cos_fin > 0.9995, f"Finish non-fused TP=1 cosine={cos_fin:.6f}"

    # Fused-shared 2-kernel path (sh_w1 -> clamped_relu2 -> sh_w2 + up_proj).
    ffn_in = (torch.randn((rows, hidden_size), generator=gen, device=device) * 0.2).to(
        torch.bfloat16
    )
    sh_w1 = (
        torch.randn((shared_inter, hidden_size), generator=gen, device=device) * 0.03
    ).to(torch.bfloat16)
    sh_w2 = (
        torch.randn((hidden_size, shared_inter), generator=gen, device=device) * 0.03
    ).to(torch.bfloat16)
    fin_fused = finish_mod.compile_mistral5_finish_combine_decode(
        0,
        hidden_size=hidden_size,
        latent_dim=latent_dim,
        shared_inter=shared_inter,
        world_size=1,
        rank=0,
        max_tokens=4,
        fuse_shared=True,
        epilogue_mode=moe_mod.M5_EPILOGUE_COMBINED_ONLY,
        active_mode=moe_mod.M5_ACTIVE_VALID_TOKENS_I32,
    )
    fin_f_scratch = finish_mod.init_mistral5_finish_scratch(device, fin_fused.layout)
    out_fin_f = torch.empty((rows, hidden_size), dtype=torch.bfloat16, device=device)
    fin_fused(
        local_latent=local_lat,
        ffn_in=ffn_in,
        routed_norm_w=rnw,
        up_w=up_w,
        sh_w1=sh_w1,
        sh_w2=sh_w2,
        valid_or_pos=valid,
        out1=out_fin_f,
        scratch=fin_f_scratch,
        clamp_scale=16.0,
        norm_eps=1e-5,
    )
    torch.cuda.synchronize(device)
    sh_h = _clamped_relu2_ref(
        ffn_in.float() @ sh_w1.float().T, 16.0, round_before_square=False
    ).to(torch.bfloat16)
    ref_fin_f = (normed.float() @ up_w.float().T + sh_h.float() @ sh_w2.float().T).to(
        torch.bfloat16
    )
    cos_fin_f = torch.nn.functional.cosine_similarity(
        out_fin_f.float().reshape(-1), ref_fin_f.float().reshape(-1), dim=0
    ).item()
    assert cos_fin_f > 0.999, f"Finish fused-shared TP=1 cosine={cos_fin_f:.6f}"

    # Single-kernel Mistral5FinishCombineKernel at max_tokens=32, latent_dim=2048 (> 1792),
    # rows in (9, 17) covering sh_w2 (rows > 8), up_proj MidM (rows >= 17), and SMEM offset!
    lat2048 = 2048
    fin_single_mid = finish_mod.compile_mistral5_finish_combine_decode(
        0,
        hidden_size=hidden_size,
        latent_dim=lat2048,
        shared_inter=shared_inter,
        world_size=1,
        rank=0,
        max_tokens=32,
        fuse_shared=True,
        epilogue_mode=moe_mod.M5_EPILOGUE_COMBINED_ONLY,
        active_mode=moe_mod.M5_ACTIVE_VALID_TOKENS_I32,
    )
    fin_sm_scratch = finish_mod.init_mistral5_finish_scratch(
        device, fin_single_mid.layout
    )
    rnw_2048 = (torch.randn((lat2048,), generator=gen, device=device) * 0.2 + 1.0).to(
        torch.bfloat16
    )
    up_w_2048 = (
        torch.randn((hidden_size, lat2048), generator=gen, device=device) * 0.02
    ).to(torch.bfloat16)
    for mid_rows in (9, 17):
        loc_m = (
            torch.randn((mid_rows, lat2048), generator=gen, device=device) * 0.3
        ).to(torch.bfloat16)
        ffn_m = (
            torch.randn((mid_rows, hidden_size), generator=gen, device=device) * 0.2
        ).to(torch.bfloat16)
        val_m = torch.tensor([mid_rows], dtype=torch.int32, device=device)
        out_m = torch.empty(
            (mid_rows, hidden_size), dtype=torch.bfloat16, device=device
        )
        fin_single_mid(
            local_latent=loc_m,
            ffn_in=ffn_m,
            routed_norm_w=rnw_2048,
            up_w=up_w_2048,
            sh_w1=sh_w1,
            sh_w2=sh_w2,
            valid_or_pos=val_m,
            out1=out_m,
            scratch=fin_sm_scratch,
            clamp_scale=16.0,
            norm_eps=1e-5,
        )
        torch.cuda.synchronize(device)
        xm = loc_m.float()
        norm_m = (
            xm
            * torch.rsqrt(xm.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
            * rnw_2048.float()
        ).to(torch.bfloat16)
        sh_hm = _clamped_relu2_ref(
            ffn_m.float() @ sh_w1.float().T, 16.0, round_before_square=False
        ).to(torch.bfloat16)
        ref_m = (
            norm_m.float() @ up_w_2048.float().T + sh_hm.float() @ sh_w2.float().T
        ).to(torch.bfloat16)
        cos_m = torch.nn.functional.cosine_similarity(
            out_m.float().reshape(-1), ref_m.reshape(-1), dim=0
        ).item()
        assert cos_m > 0.999, (
            f"Mistral5FinishCombineKernel mid-M (rows={mid_rows}, L=2048) cosine={cos_m:.6f}"
        )


def _tp2_rsag_h5632_worker(rank: int, world_size: int, port: int) -> None:
    from b12x.comm.pcie.pcie_oneshot import PCIeOneshotAllReduce
    from b12x.quantization import mxfp8

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    dist.init_process_group(
        backend="nccl",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=120),
    )
    channel = None
    try:
        hidden_size = 5632  # 44 x 128-col tiles -> owned_per_row = 22 > 16 at TP=2!
        output_dim = 640
        latent_dim = 1536
        max_tokens = 32  # ep_parts = 1 -> exercises 2-pass rsag Pass A strided loop!
        rows = 4

        channel = PCIeOneshotAllReduce.from_process_group(
            process_group=dist.group.WORLD,
            device=device,
            max_size=8 * 1024 * 1024,
            stream_affine=False,
        )
        peer_tbl, sig_tbl, shard_packs, region_packs, dev_slot, slot_bias = (
            decode_channel_sentinel_params(channel, capturing=False)
        )
        slot_mode = encode_slot_mode(dev_slot, slot_bias)
        num_banks, bank_stride, ag_off = tile_ar_bank_geometry(
            max_tokens,
            hidden_size,
            shard_packs,
            two_shot=True,
            tile_cols=TILE_COLS_128,
            max_banks=LAMPORT_MAX_BANKS,
        )
        assert num_banks == 4

        # 1. Standalone Tile-AR 128-col / 4-bank / rsag at H=5632, TP=2.
        ar_runner = compile_tile_allreduce(
            rank,
            hidden_size,
            world_size,
            rank,
            "rsag",
            "bf16",
            device_slot_selection=dev_slot,
            slot_bias=slot_bias,
            num_banks=num_banks,
            tile_cols=TILE_COLS_128,
        )
        gen = torch.Generator(device=device).manual_seed(5000 + rank * 73)
        ar_in = (
            torch.randn((rows, hidden_size), generator=gen, device=device) * 0.5
        ).to(torch.bfloat16)
        ar_out = torch.full_like(ar_in, float("nan"))
        ar_runner(
            ar_in,
            ar_out,
            peer_table_address=peer_tbl,
            signal_table_address=sig_tbl,
            shard_packs=shard_packs,
            region_packs=region_packs,
            bank_stride_packs=bank_stride,
            ag_off_packs=ag_off,
        )
        torch.cuda.synchronize(device)
        all_ar_in = [torch.empty_like(ar_in) for _ in range(world_size)]
        dist.all_gather(all_ar_in, ar_in)
        ref_ar = sum(t.float() for t in all_ar_in).to(torch.bfloat16)
        assert torch.equal(ar_out.view(torch.uint16), ref_ar.view(torch.uint16))

        # 2. Mistral5GdpWoArWideResKernel TP=2 rsag H=5632 (owned_per_row=22 > 16!).
        wo_bf16 = (
            torch.randn((hidden_size, output_dim), generator=gen, device=device) * 0.05
        ).to(torch.bfloat16)
        wo_q = mxfp8.quantize_mxfp8_rows_torch(wo_bf16)
        wo_w = wo_q.values.contiguous()
        wo_s = mxfp8.dense_scale_storage(wo_q.scale_mma).contiguous()
        gated = (
            torch.randn((rows, output_dim), generator=gen, device=device) * 0.3
        ).to(torch.bfloat16)
        wo_local = torch.empty((rows, hidden_size), dtype=torch.bfloat16, device=device)
        out_gdp = torch.full(
            (rows, hidden_size), float("nan"), dtype=torch.bfloat16, device=device
        )
        ntok = torch.tensor([rows], dtype=torch.int32, device=device)

        gdp_runner = gdp_mod.compile_mistral5_gdp_wo_ar_decode(
            rank,
            hidden_size=hidden_size,
            output_dim=output_dim,
            world_size=world_size,
            rank=rank,
            max_tokens=max_tokens,
            transport="rsag",
            epilogue_mode=gdp_mod.M5_GDP_EPILOGUE_OUTPUT_ONLY,
            num_banks=num_banks,
        )
        gdp_scratch = gdp_mod.init_mistral5_gdp_wo_ar_scratch(device, gdp_runner.layout)
        gdp_runner(
            gated=gated,
            wo_w=wo_w,
            wo_s=wo_s,
            wo_local_out=wo_local,
            num_tokens=ntok,
            scratch=gdp_scratch,
            out1=out_gdp,
            peer_table_address=peer_tbl,
            signal_table_address=sig_tbl,
            shard_packs=shard_packs,
            region_packs=region_packs,
            bank_stride_packs=bank_stride,
            ag_off_packs=ag_off,
            slot_mode=slot_mode,
        )
        torch.cuda.synchronize(device)
        assert torch.isfinite(out_gdp).all()
        local_ref_gdp = (
            gated.float()
            @ mxfp8.dequantize_mxfp8_rows_torch(wo_q.values, wo_q.scale_rows).float().T
        ).to(torch.bfloat16)
        all_gdp = [torch.empty_like(local_ref_gdp) for _ in range(world_size)]
        dist.all_gather(all_gdp, local_ref_gdp)
        ref_gdp = sum(t.float() for t in all_gdp)
        # Check tail columns 4096..5632 specifically (tiles 32..43 skipped before Blocker 2 fix!).
        cos_tail = torch.nn.functional.cosine_similarity(
            out_gdp[:, 4096:].float().reshape(-1),
            ref_gdp[:, 4096:].reshape(-1),
            dim=0,
        ).item()
        assert cos_tail > 0.998, f"GDP TP=2 rsag tail cols cosine={cos_tail:.6f}"

        # 3. Mistral5FinishCombine TP=2 rsag H=5632 (owned_per_row=22 > 16!).
        local_lat = (
            torch.randn((rows, latent_dim), generator=gen, device=device) * 0.25
        ).to(torch.bfloat16)
        rnw = torch.ones((latent_dim,), dtype=torch.bfloat16, device=device)
        up_w = (
            torch.randn(
                (hidden_size, latent_dim // world_size), generator=gen, device=device
            )
            * 0.03
        ).to(torch.bfloat16)
        shared_local = (
            torch.randn((rows, hidden_size), generator=gen, device=device) * 0.2
        ).to(torch.bfloat16)
        valid = torch.tensor([rows], dtype=torch.int32, device=device)

        fin_runner = finish_mod.compile_mistral5_finish_combine_decode(
            rank,
            hidden_size=hidden_size,
            latent_dim=latent_dim,
            world_size=world_size,
            rank=rank,
            max_tokens=max_tokens,
            latent_transport="rsag",
            mlp_transport="rsag",
            fuse_shared=False,
            epilogue_mode=moe_mod.M5_EPILOGUE_COMBINED_ONLY,
            active_mode=moe_mod.M5_ACTIVE_VALID_TOKENS_I32,
            num_banks=num_banks,
        )
        fin_scratch = finish_mod.init_mistral5_finish_scratch(device, fin_runner.layout)
        out_fin = torch.full(
            (rows, hidden_size), float("nan"), dtype=torch.bfloat16, device=device
        )
        fin_runner(
            local_latent=local_lat,
            routed_norm_w=rnw,
            up_w=up_w,
            shared_local=shared_local,
            valid_or_pos=valid,
            out1=out_fin,
            scratch=fin_scratch,
            peer_table_address=peer_tbl,
            signal_table_address=sig_tbl,
            shard_packs=shard_packs,
            region_packs=region_packs,
            bank_stride_packs=bank_stride,
            ag_off_packs=ag_off,
            slot_mode=slot_mode,
            norm_eps=1e-5,
        )
        torch.cuda.synchronize(device)
        assert torch.isfinite(out_fin).all()

        all_lat = [torch.empty_like(local_lat) for _ in range(world_size)]
        dist.all_gather(all_lat, local_lat)
        full_lat = sum(t.float() for t in all_lat).to(torch.bfloat16).float()
        full_norm = (
            full_lat * torch.rsqrt(full_lat.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
        ).to(torch.bfloat16)
        k_local = latent_dim // world_size
        local_comb = (
            full_norm[:, rank * k_local : (rank + 1) * k_local].float() @ up_w.float().T
            + shared_local.float()
        ).to(torch.bfloat16)
        all_comb = [torch.empty_like(local_comb) for _ in range(world_size)]
        dist.all_gather(all_comb, local_comb)
        ref_fin = sum(t.float() for t in all_comb)
        cos_fin_tail = torch.nn.functional.cosine_similarity(
            out_fin[:, 4096:].float().reshape(-1),
            ref_fin[:, 4096:].reshape(-1),
            dim=0,
        ).item()
        assert cos_fin_tail > 0.998, (
            f"Finish TP=2 rsag tail cols cosine={cos_fin_tail:.6f}"
        )
    finally:
        if channel is not None:
            channel.close()
        dist.destroy_process_group()


def test_cuda_mistral5_tp2_rsag_h5632_and_tile_ar_128col_parity():
    """2-GPU SM120 regression test for H=5632 TP=2 rsag (owned_per_row=22 > 16) + 128-col/4-bank Tile-AR."""
    _require_sm120(2)
    port = _free_port()
    mp.spawn(
        _tp2_rsag_h5632_worker,
        args=(2, port),
        nprocs=2,
        join=True,
    )
