"""Regression tests for W4A8 persistent decode kernel coherence, epoch wraparound, and quantizer invariants."""

from __future__ import annotations

import ast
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


def test_w4a8_scratch_scale_loads_use_coherent_ld_global_u32() -> None:
    """Intra-kernel-written scratch scales must use coherent ld_global_u32 (not ld_global_nc_u32)."""
    src = _read_decode_source("_w4a8_layer.py")
    tree = ast.parse(src)

    nc_scratch_hits: list[tuple[int, str, str]] = []
    nc_weight_count = 0
    coherent_scratch_count = 0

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
        if "ld_global_nc" in name:
            if "sf_row" in arg0 or "y_ffn_sf" in arg0 or "moe_inter_sf" in arg0:
                nc_scratch_hits.append((node.lineno, name, arg0))
            elif any(
                tok in arg0
                for tok in (
                    "w13_rp",
                    "w2_rp",
                    "w13_sfb",
                    "w2_sfb",
                    "csf_base",
                    "codes_grp",
                    "src_rec_base",
                    "vo_base",
                    "base_addr",
                    "base_grp",
                )
            ):
                nc_weight_count += 1
        elif name == "ld_global_u32" and "sf_row" in arg0:
            coherent_scratch_count += 1

    assert not nc_scratch_hits, (
        f"Found non-coherent ld_global_nc* loads on intra-kernel scratch scales: {nc_scratch_hits}"
    )
    assert coherent_scratch_count >= 17, (
        f"Expected >= 17 coherent ld_global_u32 scratch scale loads, found {coherent_scratch_count}"
    )
    assert nc_weight_count > 0, "Read-only weight/CSF loads should retain ld_global_nc*"


def test_shared_expert_smallm_splitk_uses_acq_rel_atomic() -> None:
    """_shared_expert_fc1_mxfp8_smallm_cta must use acq_rel (not release-only) on split-K arrive."""
    src = _read_decode_source("_w4a8_layer.py")
    tree = ast.parse(src)

    target_fn = None
    for node in tree.body:
        if (
            isinstance(node, ast.FunctionDef)
            and node.name == "_shared_expert_fc1_mxfp8_smallm_cta"
        ):
            target_fn = node
            break
    assert target_fn is not None

    release_only: list[int] = []
    acq_rel: list[int] = []
    for node in ast.walk(target_fn):
        if isinstance(node, ast.Call):
            fn = node.func
            name = (
                fn.id
                if isinstance(fn, ast.Name)
                else (fn.attr if isinstance(fn, ast.Attribute) else "")
            )
            if name == "_atomic_add_release_gpu_i32":
                release_only.append(node.lineno)
            elif name == "_atomic_add_acq_rel_gpu_i32":
                acq_rel.append(node.lineno)

    assert not release_only, (
        f"Found release-only atomic in _shared_expert_fc1_mxfp8_smallm_cta at lines {release_only}"
    )
    assert len(acq_rel) >= 1, (
        "Expected _atomic_add_acq_rel_gpu_i32 in _shared_expert_fc1_mxfp8_smallm_cta"
    )


def _get_func_def(tree: ast.AST, func_name: str) -> ast.FunctionDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == func_name:
            return node
    raise AssertionError(f"Function {func_name!r} not found")


def _get_kwonly_default(fn: ast.FunctionDef, arg_name: str) -> ast.expr | None:
    for arg, default in zip(fn.args.kwonlyargs, fn.args.kw_defaults, strict=True):
        if arg.arg == arg_name:
            return default
    raise AssertionError(f"Keyword-only arg {arg_name!r} not found on {fn.name!r}")


def _assert_zero_block_checked_before_min_amax(
    fn: ast.FunctionDef, *, label: str
) -> None:
    """Verify quantizer clamps via fmax_f32(..., 1e-4/min_amax) without making sc=127 unreachable."""
    clamped_vars: set[str] = set()
    zero_checked_vars: set[str] = set()
    found_scale_127 = False

    for node in ast.walk(fn):
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            tgt = node.targets[0]
            if isinstance(tgt, ast.Name) and isinstance(node.value, ast.Call):
                call_fn = node.value.func
                call_name = (
                    call_fn.id
                    if isinstance(call_fn, ast.Name)
                    else (call_fn.attr if isinstance(call_fn, ast.Attribute) else "")
                )
                if call_name == "fmax_f32" and len(node.value.args) == 2:
                    rhs = ast.unparse(node.value.args[1])
                    if "min_amax" in rhs or "0.0001" in rhs or "1e-4" in rhs:
                        clamped_vars.add(tgt.id)
        elif isinstance(node, ast.If):
            test = node.test
            if (
                isinstance(test, ast.Compare)
                and len(test.ops) == 1
                and isinstance(test.ops[0], ast.Eq)
                and len(test.comparators) == 1
                and isinstance(test.left, ast.Name)
                and "Float32(0.0)" in ast.unparse(test.comparators[0])
            ):
                body_src = "\n".join(ast.unparse(stmt) for stmt in node.body)
                if "Uint32(127)" in body_src:
                    found_scale_127 = True
                    zero_checked_vars.add(test.left.id)

    assert clamped_vars, f"{label}: expected fmax_f32(..., min_amax/1e-4) floor"
    assert found_scale_127, f"{label}: expected Uint32(127) zero-block guard"
    dead_overlap = clamped_vars & zero_checked_vars
    assert not dead_overlap, (
        f"{label}: zero-block check inspects post-clamp variable(s) {dead_overlap}, "
        "making sc_byte=127 unreachable on all-zero blocks"
    )


def test_router_sqrtsoftplus_fastmath_and_mxfp8_min_amax_invariants() -> None:
    """Router sqrtsoftplus uses fastmath=False; shared MXFP8 helpers keep min_amax=0.0 default and preserve sc=127."""
    router_src = _read_decode_source("_wo_router.py")
    router_tree = ast.parse(router_src)

    # Scope fastmath=False check to router score/sqrtsoftplus functions so future
    # unrelated helpers in _wo_router.py are not falsely blocked.
    router_fns = [
        fn
        for fn in ast.walk(router_tree)
        if isinstance(fn, ast.FunctionDef)
        and (
            fn.name.startswith("router_")
            or "sqrtsoftplus" in ast.unparse(fn)
            or "log1p" in ast.unparse(fn)
        )
    ]
    assert router_fns, "Expected router functions in _wo_router.py"
    fastmath_true_sites: list[tuple[str, int]] = []
    sqrtsoftplus_checked_calls = 0
    for fn in router_fns:
        for node in ast.walk(fn):
            if not isinstance(node, ast.Call):
                continue
            fn_name = (
                node.func.attr
                if isinstance(node.func, ast.Attribute)
                else (node.func.id if isinstance(node.func, ast.Name) else "")
            )
            for kw in node.keywords:
                if kw.arg == "fastmath" and isinstance(kw.value, ast.Constant):
                    if kw.value.value is True:
                        fastmath_true_sites.append((fn.name, node.lineno))
                    elif kw.value.value is False and fn_name in ("log1p", "sqrt"):
                        sqrtsoftplus_checked_calls += 1
    assert not fastmath_true_sites, (
        f"Found fastmath=True in _wo_router.py router functions: {fastmath_true_sites}"
    )
    assert sqrtsoftplus_checked_calls >= 10, (
        f"Expected >=10 log1p/sqrt fastmath=False calls across router sqrtsoftplus paths, "
        f"found {sqrtsoftplus_checked_calls}"
    )

    mhc_tree = ast.parse(_read_decode_source("_mhc_norm.py"))
    midm_tree = ast.parse(_read_decode_source("_midm_ops.py"))
    w4a8_tree = ast.parse(_read_decode_source("_w4a8_layer.py"))

    # 1. Shared helpers must keep default min_amax = 0.0 so untargeted sibling kernels
    #    (_trellismx_layer.py, _mistral5_*) are not silently altered.
    shared_helpers = (
        (mhc_tree, "_mhc_norm.py", "rmsnorm_mxfp8_tile_warp", True),
        (midm_tree, "_midm_ops.py", "wo_a_inv_rope_quant_mxfp8_cta", True),
        (midm_tree, "_midm_ops.py", "wo_a_midm_mxfp8_cta", False),
        (router_tree, "_wo_router.py", "_quant_bf16x8_to_mxfp8_4lane", True),
        (router_tree, "_wo_router.py", "_store_mxfp8_n32_4lane", True),
        (router_tree, "_wo_router.py", "wo_a_midm_smem_cta", False),
        (router_tree, "_wo_router.py", "wo_a_smallm_n32_cta", False),
    )
    for tree, filename, fn_name, has_quant in shared_helpers:
        fn = _get_func_def(tree, fn_name)
        default = _get_kwonly_default(fn, "min_amax")
        assert isinstance(default, ast.Constant) and default.value == 0.0, (
            f"{filename}:{fn_name} must default min_amax=0.0, got {ast.unparse(default) if default else None}"
        )
        if has_quant:
            _assert_zero_block_checked_before_min_amax(
                fn, label=f"{filename}:{fn_name}"
            )

    # 2. Every W4A8 call site to those shared helpers must opt into min_amax=1e-4 explicitly.
    helper_names = {fn_name for _, _, fn_name, _ in shared_helpers}
    w4a8_calls = 0
    missing_min_amax: list[tuple[int, str]] = []
    for node in ast.walk(w4a8_tree):
        if not isinstance(node, ast.Call):
            continue
        fn_ref = node.func
        name = (
            fn_ref.id
            if isinstance(fn_ref, ast.Name)
            else (fn_ref.attr if isinstance(fn_ref, ast.Attribute) else "")
        )
        if name not in helper_names:
            continue
        w4a8_calls += 1
        kw_map = {kw.arg: ast.unparse(kw.value) for kw in node.keywords}
        val = kw_map.get("min_amax")
        if val is None or ("0.0001" not in val and "1e-4" not in val):
            missing_min_amax.append((node.lineno, f"{name}(min_amax={val})"))
    assert w4a8_calls >= 19, (
        f"Expected >= 19 W4A8 helper call sites, found {w4a8_calls}"
    )
    assert not missing_min_amax, (
        f"W4A8 call sites missing explicit 1e-4 min_amax opt-in: {missing_min_amax}"
    )

    # 3. Internal W4A8-only quantizers must preserve sc_byte=127 for all-zero blocks.
    for fn_name in (
        "_run_fc1_paired_n64_task",
        "kernel",
    ):
        fn = _get_func_def(w4a8_tree, fn_name)
        _assert_zero_block_checked_before_min_amax(
            fn, label=f"_w4a8_layer.py:{fn_name}"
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


@pytest.mark.parametrize(
    ("m", "max_tokens", "ffn_only"),
    [
        (16, 16, False),  # SmallM full-layer overlapped drain (rows=16 > 8)
        (16, 16, True),  # SmallM FFN-only overlapped drain
        (32, 64, False),  # MidM full-layer overlapped drain
    ],
)
def test_w4a8_overlapped_drain_ep24_wraparound_and_epoch_rollover_cuda(
    m: int, max_tokens: int, ffn_only: bool
) -> None:
    """Verify use_p4_overlapped_drain survives 24-bit ep24 wraparound and 31-bit epoch rollover."""
    from b12x.decode import (
        compile_w4a8_decode_layer,
        init_w4a8_decode_scratch,
    )
    from b12x.moe._shared.kernels.w4a8.weights import (
        W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
    )

    from .test_w4a8_decode_layer import _build_synthetic_layer_inputs, _require_sm120

    _require_sm120(1)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)

    hidden_size = 5120
    inter_local = 768
    experts = 64
    top_k = 6
    local_groups = 2
    rank_dim = 1024
    group_width = 4096
    shared_inter = 256
    num_tiles = hidden_size // 256

    d = _build_synthetic_layer_inputs(
        rank=0,
        world_size=1,
        m=m,
        hidden_size=hidden_size,
        inter_local=inter_local,
        experts=experts,
        top_k=top_k,
        local_groups=local_groups,
        rank_dim=rank_dim,
        group_width=group_width,
        shared_inter=shared_inter,
        weight_pack=W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
        csf_inline=False,
        device=device,
        has_token_scale=not ffn_only,
    )
    runner = compile_w4a8_decode_layer(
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
        ffn_only=ffn_only,
        weight_pack=W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
        has_token_scale=not ffn_only,
        score_func="sqrtsoftplus",
    )
    layout = runner.layout
    scratch = torch.empty((layout.total_bytes,), dtype=torch.uint8, device=device)
    init_w4a8_decode_scratch(scratch, layout)

    n_pad = ((m + 127) // 128) * 128
    k_pad = (((hidden_size // 32) + 3) // 4) * 4
    attn_in = (
        torch.randn((m, hidden_size), dtype=torch.bfloat16, device=device) * 0.2
        if ffn_only
        else d["attn_out"]
    )

    def _run_once():
        resid_out = torch.empty_like(d["resid_in"])
        next_y_norm = torch.empty((m, hidden_size), dtype=torch.bfloat16, device=device)
        next_y_fp8 = torch.empty((m, hidden_size), dtype=torch.uint8, device=device)
        next_y_sf_rows = torch.empty(
            (m, hidden_size // 32), dtype=torch.uint8, device=device
        )
        next_y_sf_mma = torch.empty((n_pad * k_pad,), dtype=torch.uint8, device=device)
        next_pre_mix = torch.empty((m, 4), dtype=torch.float32, device=device)
        kwargs = dict(
            attn_out=attn_in,
            resid_in=d["resid_in"],
            resid_out=resid_out,
            w13_rp=d["w13_rp"],
            w13_sfb=d["w13_sfb"],
            alpha13=d["alpha13"],
            w2_rp=d["w2_rp"],
            w2_sfb=d["w2_sfb"],
            alpha2=d["alpha2"],
            router_w=d["router_w"],
            scratch=scratch,
            ffn_fn=d["ffn_fn"],
            ffn_scale=d["ffn_scale"],
            ffn_bias=d["ffn_bias"],
            next_norm_w=d["next_norm_w"],
            correction_bias=d["correction_bias"],
            sh_gu_w=d["sh_gu_w"],
            sh_gu_s=d["sh_gu_s"],
            sh_down_w=d["sh_down_w"],
            sh_down_s=d["sh_down_s"],
            next_y_norm=next_y_norm,
            next_y_fp8=next_y_fp8,
            next_y_sf_rows=next_y_sf_rows,
            next_y_sf_mma=next_y_sf_mma,
            next_pre_mix=next_pre_mix,
        )
        if not ffn_only:
            kwargs.update(
                positions=d["positions"],
                cos_sin=d["cos_sin"],
                wo_a_w=d["wo_a_w"],
                wo_a_s=d["wo_a_s"],
                wo_b_w=d["wo_b_w"],
                wo_b_s=d["wo_b_s"],
                attn_fn=d["attn_fn"],
                attn_scale=d["attn_scale"],
                attn_bias=d["attn_bias"],
                ffn_norm_w=d["ffn_norm_w"],
                token_scale=d["token_scale"],
            )
        runner(**kwargs)
        torch.cuda.synchronize(device)
        return resid_out, next_y_norm, next_y_fp8, next_pre_mix

    # 1. Baseline at epoch 0 -> 1.
    ref_resid, ref_norm, ref_fp8, ref_pre = _run_once()
    assert _read_i32_from_scratch(scratch, layout.epoch_word_off) == 1
    ready_off = layout.ffn_dag_ctrl_off + 13 * 128
    ready_words = _read_u32_slice_from_scratch(scratch, ready_off, num_tiles)
    # Confirm use_p4_overlapped_drain actually ran and populated all tiles with non-zero ep24.
    expected_ep1 = (1 & 0x003FFFFF) | 0x00400000
    assert all((w >> 8) == expected_ep1 for w in ready_words), (
        f"Expected overlapped drain ready-tile tag 0x{expected_ep1:06x}, got {[hex(w) for w in ready_words]}"
    )
    assert sorted(w & 0xFF for w in ready_words) == list(range(num_tiles))

    # 2. Seed epoch_word_off = 0x00FFFFFF with zeroed ready-tile slots (exact 2^24 wraparound bug).
    init_w4a8_decode_scratch(scratch, layout)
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

    # 4. Pre-poison every ready-tile slot with colliding stale (expected_ep_wrap0 << 8) | 0
    #    at epoch_word_off = 0x00FFFFFF; Phase 1/FFN-only clear must scrub stale tags before Phase 4.
    init_w4a8_decode_scratch(scratch, layout)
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
    init_w4a8_decode_scratch(scratch, layout)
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


@pytest.mark.parametrize(
    ("m", "max_tokens", "ffn_only"),
    [
        (
            16,
            16,
            True,
        ),  # SmallM FFN-only quantizer + SmallM FC1 + Shared FC1 + Post-FFN RMSNorm
        (
            32,
            64,
            False,
        ),  # MidM Phase-1 RMSNorm + WO-A + MidM FC1 + Shared FC1 + Post-FFN RMSNorm
    ],
)
def test_w4a8_mxfp8_zero_block_scale_127_and_min_amax_floor_cuda(
    m: int, max_tokens: int, ffn_only: bool
) -> None:
    """All-zero MXFP8 blocks must keep exponent byte 127 (2^0) while tiny non-zero blocks floor at 105 (2^-22)."""
    from b12x.decode import (
        compile_w4a8_decode_layer,
        init_w4a8_decode_scratch,
    )
    from b12x.moe._shared.kernels.w4a8.weights import (
        W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
    )

    from .test_w4a8_decode_layer import _build_synthetic_layer_inputs, _require_sm120

    _require_sm120(1)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)

    hidden_size = 5120
    inter_local = 768
    experts = 64
    top_k = 6
    local_groups = 2
    rank_dim = 1024
    group_width = 4096
    shared_inter = 256
    groups_k = hidden_size // 32

    d = _build_synthetic_layer_inputs(
        rank=0,
        world_size=1,
        m=m,
        hidden_size=hidden_size,
        inter_local=inter_local,
        experts=experts,
        top_k=top_k,
        local_groups=local_groups,
        rank_dim=rank_dim,
        group_width=group_width,
        shared_inter=shared_inter,
        weight_pack=W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
        csf_inline=False,
        device=device,
        has_token_scale=not ffn_only,
    )
    runner = compile_w4a8_decode_layer(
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
        ffn_only=ffn_only,
        weight_pack=W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
        has_token_scale=not ffn_only,
        score_func="sqrtsoftplus",
    )
    layout = runner.layout
    scratch = torch.empty((layout.total_bytes,), dtype=torch.uint8, device=device)
    init_w4a8_decode_scratch(scratch, layout)

    n_pad = ((m + 127) // 128) * 128
    k_pad = (((hidden_size // 32) + 3) // 4) * 4

    # Construct inputs exercising BOTH exact all-zero blocks (expect scale byte 127 = 2^0)
    # and tiny non-zero blocks with 0 < amax < 1e-4 (expect scale byte 105 = 2^-22).
    next_norm_w = d["next_norm_w"].clone()
    next_norm_w[:32] = 0.0
    next_norm_w[32:64] = 1e-6

    if ffn_only:
        attn_in = (
            torch.randn((m, hidden_size), dtype=torch.bfloat16, device=device) * 0.2
        )
        attn_in[0].zero_()
        attn_in[1].fill_(1e-6)
        ffn_norm_w = None
    else:
        attn_in = d["attn_out"].clone()
        attn_in[0].zero_()
        ffn_norm_w = d["ffn_norm_w"].clone()
        ffn_norm_w[:32] = 0.0
        ffn_norm_w[32:64] = 1e-6

    def _run_layer(
        *,
        attn_arg: torch.Tensor,
        resid_arg: torch.Tensor,
        ffn_norm_arg: torch.Tensor | None,
        next_norm_arg: torch.Tensor,
    ):
        resid_out = torch.empty_like(resid_arg)
        next_y_norm = torch.empty((m, hidden_size), dtype=torch.bfloat16, device=device)
        next_y_fp8 = torch.empty((m, hidden_size), dtype=torch.uint8, device=device)
        next_y_sf_rows = torch.empty((m, groups_k), dtype=torch.uint8, device=device)
        next_y_sf_mma = torch.empty((n_pad * k_pad,), dtype=torch.uint8, device=device)
        next_pre_mix = torch.empty((m, 4), dtype=torch.float32, device=device)
        kwargs = dict(
            attn_out=attn_arg,
            resid_in=resid_arg,
            resid_out=resid_out,
            w13_rp=d["w13_rp"],
            w13_sfb=d["w13_sfb"],
            alpha13=d["alpha13"],
            w2_rp=d["w2_rp"],
            w2_sfb=d["w2_sfb"],
            alpha2=d["alpha2"],
            router_w=d["router_w"],
            scratch=scratch,
            ffn_fn=d["ffn_fn"],
            ffn_scale=d["ffn_scale"],
            ffn_bias=d["ffn_bias"],
            next_norm_w=next_norm_arg,
            correction_bias=d["correction_bias"],
            sh_gu_w=d["sh_gu_w"],
            sh_gu_s=d["sh_gu_s"],
            sh_down_w=d["sh_down_w"],
            sh_down_s=d["sh_down_s"],
            next_y_norm=next_y_norm,
            next_y_fp8=next_y_fp8,
            next_y_sf_rows=next_y_sf_rows,
            next_y_sf_mma=next_y_sf_mma,
            next_pre_mix=next_pre_mix,
        )
        if not ffn_only:
            kwargs.update(
                positions=d["positions"],
                cos_sin=d["cos_sin"],
                wo_a_w=d["wo_a_w"],
                wo_a_s=d["wo_a_s"],
                wo_b_w=d["wo_b_w"],
                wo_b_s=d["wo_b_s"],
                attn_fn=d["attn_fn"],
                attn_scale=d["attn_scale"],
                attn_bias=d["attn_bias"],
                ffn_norm_w=ffn_norm_arg,
                token_scale=d["token_scale"],
            )
        runner(**kwargs)
        torch.cuda.synchronize(device)
        return next_y_norm, next_y_fp8, next_y_sf_rows

    # 1. Mixed run: verifies BOTH zero blocks (127) and tiny non-zero blocks (105)
    #    across FFN-only / Phase-1 RMSNorm (y_ffn_sf), WO-A (_store_mxfp8_n32_4lane),
    #    Shared FC1 (_store_mxfp8_n32_4lane), and Post-FFN RMSNorm (next_y_sf_rows).
    _, next_y_fp8, next_y_sf_rows = _run_layer(
        attn_arg=attn_in,
        resid_arg=d["resid_in"],
        ffn_norm_arg=ffn_norm_w,
        next_norm_arg=next_norm_w,
    )
    work_base = layout.sync_bytes
    y_ffn_sf = scratch[
        work_base + layout.y_ffn_sf_off : work_base + layout.y_ffn_sf_off + m * groups_k
    ].view(m, groups_k)
    y_ffn_fp8 = scratch[
        work_base + layout.y_ffn_fp8_off : work_base
        + layout.y_ffn_fp8_off
        + m * hidden_size
    ].view(m, hidden_size)

    # Post-FFN rmsnorm_mxfp8_tile_warp(..., min_amax=1e-4): block 0 is all-zero -> 127;
    # block 1 on active rows has 0 < amax < 1e-4 -> floored at 105.
    assert (next_y_sf_rows[:, 0] == 127).all(), (
        f"Post-FFN zero block expected scale 127, got {next_y_sf_rows[:, 0].unique().tolist()}"
    )
    assert ((next_y_fp8[:, :32] & 0x7F) == 0).all()
    assert (next_y_sf_rows[2:, 1] == 105).all(), (
        f"Post-FFN tiny non-zero block expected floored scale 105, got {next_y_sf_rows[2:, 1].unique().tolist()}"
    )

    if ffn_only:
        # FFN-only quantizer (_w4a8_layer.py): row 0 all-zero -> 127; row 1 tiny 1e-6 -> 105.
        assert (y_ffn_sf[0] == 127).all(), (
            f"FFN-only zero row expected scale 127, got {y_ffn_sf[0].unique().tolist()}"
        )
        assert ((y_ffn_fp8[0] & 0x7F) == 0).all()
        assert (y_ffn_sf[1] == 105).all(), (
            f"FFN-only tiny row expected floored scale 105, got {y_ffn_sf[1].unique().tolist()}"
        )
        # Shared FC1 (_store_mxfp8_n32_4lane(..., min_amax=1e-4)): row 0 receives all-zero y_ffn -> 127.
        sh_sf_off = (
            work_base
            + layout.shared_inter_off
            + ((max_tokens * shared_inter + 15) // 16) * 16
        )
        sh_sf_stride = ((shared_inter // 32 + 3) // 4) * 4
        sh_inter_sf = scratch[sh_sf_off : sh_sf_off + m * sh_sf_stride].view(
            m, sh_sf_stride
        )
        assert (sh_inter_sf[0, : shared_inter // 32] == 127).all(), (
            f"Shared FC1 zero row expected scale 127, got {sh_inter_sf[0, : shared_inter // 32].unique().tolist()}"
        )
    else:
        # Phase-1 rmsnorm_mxfp8_tile_warp(..., min_amax=1e-4): block 0 -> 127; block 1 -> 105.
        assert (y_ffn_sf[:, 0] == 127).all(), (
            f"Phase-1 zero block expected scale 127, got {y_ffn_sf[:, 0].unique().tolist()}"
        )
        assert ((y_ffn_fp8[:, :32] & 0x7F) == 0).all()
        assert (y_ffn_sf[2:, 1] == 105).all(), (
            f"Phase-1 tiny non-zero block expected floored scale 105, got {y_ffn_sf[2:, 1].unique().tolist()}"
        )
        # MidM WO-A output (_store_mxfp8_n32_4lane(..., min_amax=1e-4)): row 0 attn_out == 0 -> 127.
        wo_cols = local_groups * rank_dim
        wo_sf_off = work_base + layout.wo_tmp_off + max_tokens * wo_cols
        wo_tmp_sf = scratch[wo_sf_off : wo_sf_off + m * (wo_cols // 32)].view(
            m, wo_cols // 32
        )
        assert (wo_tmp_sf[0] == 127).all(), (
            f"WO-A zero row expected scale 127, got {wo_tmp_sf[0].unique().tolist()}"
        )

    # 2. All-zero launch: guarantees every routed FC1 pair (moe_inter_sf) and every shared FC1 row
    #    quantizes exact all-zero SwiGLU blocks and must emit scale byte 127 (never 105).
    zero_attn = torch.zeros_like(attn_in)
    zero_resid = torch.zeros_like(d["resid_in"])
    zero_ffn_norm = torch.zeros_like(d["ffn_norm_w"]) if not ffn_only else None
    _, zero_next_fp8, zero_next_sf = _run_layer(
        attn_arg=zero_attn,
        resid_arg=zero_resid,
        ffn_norm_arg=zero_ffn_norm,
        next_norm_arg=d["next_norm_w"],
    )
    assert (zero_next_sf == 127).all(), (
        f"All-zero run next_y_sf_rows expected 127, got {zero_next_sf.unique().tolist()}"
    )
    assert ((zero_next_fp8 & 0x7F) == 0).all()

    inter_pad = ((inter_local + 127) // 128) * 128
    active_pairs = m * top_k
    moe_sf_bytes = active_pairs * (inter_pad // 32)
    moe_inter_sf = scratch[
        work_base + layout.moe_inter_sf_off : work_base
        + layout.moe_inter_sf_off
        + moe_sf_bytes
    ].view(active_pairs, inter_pad // 32)
    assert (moe_inter_sf[:, : inter_local // 32] == 127).all(), (
        f"All-zero FC1 moe_inter_sf expected 127, got {moe_inter_sf[:, : inter_local // 32].unique().tolist()}"
    )
