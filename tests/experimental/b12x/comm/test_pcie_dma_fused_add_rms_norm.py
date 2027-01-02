"""GPU & CPU tests for compressed PCIe DMA streaming codecs, fused Add+RMSNorm, and DCP nanosleep."""

from __future__ import annotations

import pathlib
import re
import subprocess
import tempfile
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from b12x.comm.pcie import _dma_kernels as dk
from b12x.comm.pcie import pcie_dma


def _ref_add_rms_norm(
    res: torch.Tensor,
    delta_bf16: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    round_before_weight: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    res_new = (res.float() + delta_bf16.float()).to(torch.bfloat16)
    rf = res_new.float()
    inv_rms = torch.rsqrt((rf * rf).mean(dim=-1, keepdim=True) + eps)
    normed = rf * inv_rms
    if round_before_weight:
        normed = normed.to(torch.bfloat16).float()
    norm_out = (normed * weight.float()).to(torch.bfloat16)
    return res_new, norm_out


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    ("wire_mode", "codec"),
    [("i8_ring", "i8"), ("ring", "e4m3"), ("mx_ring", "mx")],
)
def test_dma_codec_streaming_and_fused_add_rms_norm_gpu(
    wire_mode: str, codec: str
) -> None:
    pytest.importorskip("cutlass")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)

    launchers = dk.compile_launchers(world_size=4, wire_mode=wire_mode)
    kernels = dk.DmaKernels(ipc=None)
    kernels.install(launchers)
    suffix = "" if codec == "e4m3" else f"_{codec}"
    q_fn = getattr(kernels, f"dma_quant{suffix}")
    dq_fn = getattr(kernels, f"dma_dequant_store{suffix}")
    daq_fn = getattr(kernels, f"dma_dequant_add_quant{suffix}")
    rms_fn = getattr(kernels, f"dma_dequant_add_rms_norm{suffix}")

    for rows, hidden, pad_bytes in [
        (1, 128, 0),
        (3, 128, 4),
        (7, 384, 4),
        (16, 6144, 0),
        (16, 8192, 0),
        (128, 6144, 0),
    ]:
        elems = rows * hidden
        blocks = elems // 128
        gen = torch.Generator(device=device).manual_seed(100 + rows + hidden)
        src = (
            torch.randn(
                rows, hidden, dtype=torch.bfloat16, device=device, generator=gen
            )
            * 2.5
        )
        if rows >= 3:
            src[0].zero_()
            src[1, 17] = 311.0
            src[2, 5] = -0.0002
        local = (
            torch.randn(
                rows, hidden, dtype=torch.bfloat16, device=device, generator=gen
            )
            * 1.5
        )
        res = (
            torch.randn(
                rows, hidden, dtype=torch.bfloat16, device=device, generator=gen
            )
            * 3.0
        )
        weight = (
            torch.randn(hidden, dtype=torch.bfloat16, device=device, generator=gen)
            * 0.5
            + 1.0
        )

        p_buf = torch.empty(elems + pad_bytes + 16, dtype=torch.uint8, device=device)
        p_in = p_buf[pad_bytes : pad_bytes + elems]
        s_dtype = torch.uint8 if codec == "mx" else torch.float32
        s_len = blocks * (4 if codec == "mx" else 1)
        s_in = torch.empty(s_len, dtype=s_dtype, device=device)
        p_buf2 = torch.empty(elems + pad_bytes + 16, dtype=torch.uint8, device=device)
        p_out = p_buf2[pad_bytes : pad_bytes + elems]
        s_out = torch.empty_like(s_in)
        dq_out = torch.empty_like(src)
        daq_bf16 = torch.empty_like(src)
        dq_sum = torch.empty_like(src)

        q_fn(src.data_ptr(), p_in.data_ptr(), s_in.data_ptr(), elems)
        dq_fn(dq_out.data_ptr(), p_in.data_ptr(), s_in.data_ptr(), elems)
        daq_fn(
            daq_bf16.data_ptr(),
            local.data_ptr(),
            p_in.data_ptr(),
            s_in.data_ptr(),
            p_out.data_ptr(),
            s_out.data_ptr(),
            elems,
            True,
        )
        dq_fn(dq_sum.data_ptr(), p_out.data_ptr(), s_out.data_ptr(), elems)
        torch.cuda.synchronize(device)

        assert torch.isfinite(dq_out).all()
        if rows >= 3:
            assert (dq_out[0] == 0).all()
        # Verify bit-exact decode parity for dequant_store and <=1 BF16 ULP
        # (from FP32 FMA contraction on BF16 halfway ties) for dequant_add_quant.
        if codec == "i8":
            decoded_f32 = (
                p_in.view(torch.int8).float().view(-1, 128) * s_in.view(-1, 1)
            ).view(rows, hidden)
        elif codec == "e4m3":
            decoded_f32 = (
                p_in.view(torch.float8_e4m3fn).float().view(-1, 128) * s_in.view(-1, 1)
            ).view(rows, hidden)
        else:
            sc_f32 = torch.ldexp(
                torch.ones_like(s_in, dtype=torch.float32), s_in.to(torch.int32) - 127
            )
            decoded_f32 = (
                p_in.view(torch.float8_e4m3fn).float().view(-1, 32) * sc_f32.view(-1, 1)
            ).view(rows, hidden)
        assert torch.equal(dq_out, decoded_f32.to(torch.bfloat16))
        ref_sum = (local.float() + decoded_f32).to(torch.bfloat16)
        max_bf16_ulp = (
            (
                daq_bf16.view(torch.int16).to(torch.int32)
                - ref_sum.view(torch.int16).to(torch.int32)
            )
            .abs()
            .max()
            .item()
        )
        assert max_bf16_ulp <= 1, f"{codec} pad={pad_bytes} max_bf16_ulp={max_bf16_ulp}"

        for rbw in (True, False):
            res_out = torch.empty_like(res)
            norm_out = torch.empty_like(res)
            rms_fn(
                res_out.data_ptr(),
                norm_out.data_ptr(),
                res.data_ptr(),
                weight.data_ptr(),
                p_out.data_ptr(),
                s_out.data_ptr(),
                rows,
                hidden,
                1e-5,
                rbw,
            )
            torch.cuda.synchronize(device)
            ref_res, ref_norm = _ref_add_rms_norm(res, dq_sum, weight, 1e-5, rbw)
            assert torch.equal(res_out, ref_res)
            max_abs = (norm_out.float() - ref_norm.float()).abs().max().item()
            assert max_abs <= 0.03125, f"{codec} rbw={rbw} max_abs={max_abs}"
            torch.testing.assert_close(norm_out, ref_norm, atol=0.03125, rtol=1e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_dma_codec_and_fused_rms_zero_local_spills_cuobjdump(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("cutlass")
    from b12x._lib import compiler as b12x_compiler
    from tests.experimental.b12x.test_sm120_decode_pdl import (
        _extract_em_cuda_cubins,
        _find_cuobjdump,
    )

    cuobjdump = _find_cuobjdump()
    if cuobjdump is None:
        pytest.skip("cuobjdump not available")

    with tempfile.TemporaryDirectory() as td:
        monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", td)
        b12x_compiler.clear_compile_cache()
        for fn in (
            dk._compiled_quant,
            dk._compiled_dequant_store,
            dk._compiled_dequant_add_quant,
            dk._compiled_dequant_add_rms_norm,
        ):
            fn.cache_clear()
        torch.cuda.set_device(0)
        dk.compile_launchers(world_size=4, wire_mode="i8_ring")

        checked = 0
        for obj_path in sorted(pathlib.Path(td).rglob("*.o")):
            for idx, cubin in enumerate(_extract_em_cuda_cubins(obj_path)):
                cp = pathlib.Path(td) / f"{obj_path.stem}_{idx}.cubin"
                cp.write_bytes(cubin)
                res = subprocess.check_output(
                    [cuobjdump, "--dump-resource-usage", str(cp)], text=True
                )
                if any(
                    k in res
                    for k in (
                        "QuantLaunch",
                        "DequantStoreLaunch",
                        "DequantAddQuantLaunch",
                        "DequantAddRmsNormLaunch",
                    )
                ):
                    checked += 1
                    m_local = re.search(r"LOCAL:(\d+)", res)
                    assert m_local is not None and int(m_local.group(1)) == 0, res
        assert checked >= 5, f"expected >=5 codec cubins checked, got {checked}"


@pytest.mark.parametrize("pieces", [1, 2])
@pytest.mark.parametrize("fp8_mode", ["i8_ring", "i8"])
def test_memop_compressed_ring_ag_wait_relaxation_and_fused_rms_dispatch(
    monkeypatch: pytest.MonkeyPatch,
    fp8_mode: str,
    pieces: int,
) -> None:
    main_waits: list[int] = []
    copy_waits: list[int] = []
    sent_records: list[int] = []
    ops: list[tuple[str, int]] = []

    class _FakeEvent:
        def __init__(self, idx: int) -> None:
            self.idx = idx

        def record(self, stream) -> None:
            if stream.name == "copy" and 0 <= self.idx < pcie_dma.FLAG_SLOTS:
                sent_records.append(self.idx)

    class _FakeStream:
        def __init__(self, name: str) -> None:
            self.name = name

        def wait_event(self, ev) -> None:
            if self.name == "main":
                main_waits.append(ev.idx)
            elif self.name == "copy":
                copy_waits.append(ev.idx)

        def wait_stream(self, other) -> None:
            del other

    main_stream = _FakeStream("main")
    copy_stream = _FakeStream("copy")
    flag_stream = _FakeStream("flag")
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev=None: main_stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: nullcontext())
    monkeypatch.setattr(torch.cuda, "set_device", lambda dev=None: None)

    ch = object.__new__(pcie_dma.PCIeDmaAllReduce)
    ch.world_size = 4
    ch.rank = 1
    ch.device = torch.device("cpu")
    ch._closed = False
    ch.all_reduce_capable = True
    ch.half_slot_all_reduce = False
    ch.max_bytes = 64 << 20
    ch.min_bytes = 0
    ch.all_reduce_max_bytes = 64 << 20
    ch.shard_capacity = 16 << 20
    ch._fp8 = fp8_mode
    ch._fp8_stage = torch.empty(4 * 16384, dtype=torch.uint8)
    ch._fp8_stage_stride = 16384
    ch._pieces_override = pieces
    ch._pick_pieces = lambda _elems, _bytes: pieces
    ch._use_memop_sync = True
    ch._copy_stream = copy_stream
    ch._flag_stream = flag_stream
    ch._input_ready = _FakeEvent(-1)
    ch._ag_ready = _FakeEvent(-2)
    ch._piece_events = [_FakeEvent(2000 + i) for i in range(pcie_dma.MAX_PIECES)]
    ch._a2a_qdone = [_FakeEvent(3000 + i) for i in range(pcie_dma.MAX_PIECES)]
    ch._sent_events = [_FakeEvent(i) for i in range(pcie_dma.FLAG_SLOTS)]
    ch._copied_events = [_FakeEvent(1000 + i) for i in range(pcie_dma.FLAG_SLOTS)]
    ch._scratch_slots = 6
    ch._const_one = torch.ones(1, dtype=torch.int32)
    ch._ar_scratch_ptr = lambda owner, step: 0x100000 + owner * 0x10000 + step * 0x1000
    ch._flag_ptr = lambda r, s: 0x200000 + r * 0x1000 + s * 128
    ch._wait_flags = lambda slots, use_memop: ops.append(("wait_flags", slots[0]))
    ch._finish_done_barrier = lambda *a, **k: ops.append(("done_barrier", 0))
    ch._kernels = SimpleNamespace(
        dma_copy=lambda dst, src, nbytes: ops.append(("copy", nbytes)),
        dma_add=lambda dst, a, b, n, dc: ops.append(("add", n)),
        dma_sm_copy=lambda dst, src, nbytes: ops.append(("sm_copy", nbytes)),
        dma_quant_i8=lambda *a: ops.append(("quant_i8", a[3])),
        dma_dequant_store_i8=lambda *a: ops.append(("dequant_store_i8", a[3])),
        dma_dequant_add_quant_i8=lambda *a: ops.append(("dequant_add_quant_i8", a[6])),
        dma_dequant_add_rms_norm_i8=lambda *a: ops.append(
            ("dequant_add_rms_norm_i8", a[6])
        ),
    )

    assert ch.uses_memop_sync is True
    # 16 rows / 4 ranks = 4 rows/shard, evenly divisible by pieces=1 and pieces=2.
    inp = torch.empty((16, 128), dtype=torch.bfloat16)
    out = torch.empty_like(inp)
    ch._run_prepared_ring(inp, out)

    expected_main_waits = (
        []
        if fp8_mode == "i8_ring"
        else [k * pieces + p for k in range(3) for p in range(pieces)]
    )
    assert main_waits == expected_main_waits
    assert sent_records == expected_main_waits

    # Verify cross-stream copy_stream waits:
    # - Always starts with _input_ready (-1).
    # - For i8_ring: k=0 waits on _a2a_qdone[p] (3000+p), k=1..5 wait on add_done[p] (2000+p).
    # - For i8 (AG-only): k=0 waits on nothing extra, k=1..2 wait on add_done[p],
    #   k=3 (AG start) waits on _ag_ready (-2), k=4..5 wait on add_done[p].
    if fp8_mode == "i8_ring":
        expected_copy_waits = (
            [-1]
            + [3000 + p for p in range(pieces)]
            + [2000 + p for _ in range(5) for p in range(pieces)]
        )
    else:
        expected_copy_waits = (
            [-1]
            + [2000 + p for _ in range(2) for p in range(pieces)]
            + [-2 for _ in range(pieces)]
            + [2000 + p for _ in range(2) for p in range(pieces)]
        )
    assert copy_waits == expected_copy_waits

    # Verify supports_fused_add_rms_norm and fused epilogue dispatch on i8_ring.
    if fp8_mode == "i8_ring":
        assert ch.supports_fused_add_rms_norm(inp) is True
        assert (
            ch.supports_fused_add_rms_norm(torch.empty((6, 128), dtype=torch.bfloat16))
            is False
        )
        ops.clear()
        res = torch.empty_like(inp)
        weight = torch.empty((128,), dtype=torch.bfloat16)
        res_out = torch.empty_like(inp)
        norm_out = torch.empty_like(inp)
        state = SimpleNamespace(require_runtime=lambda _r: None)
        got_out, got_res_out = ch._run_prepared_fused_add_rms_norm(
            inp,
            res,
            weight,
            1e-5,
            out=norm_out,
            residual_out=res_out,
            round_before_weight=True,
            state=state,
        )
        assert got_out is norm_out
        assert got_res_out is res_out
        fused_calls = [op for op in ops if op[0] == "dequant_add_rms_norm_i8"]
        assert len(fused_calls) == 4 * pieces  # (1 owner + 3 remote AG shards) * pieces
        assert all(rows == 4 // pieces for _, rows in fused_calls)
        assert not any(op[0] == "dequant_store_i8" for op in ops)
    else:
        assert ch.supports_fused_add_rms_norm(inp) is False


def test_memop_compressed_single_piece_crossover(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify _pieces_override=0 clamps <= 16 MiB compressed memop ring shards to pieces=1 and keeps > 16 MiB at pieces=2."""

    class _FakeEvent:
        def record(self, _stream) -> None:
            pass

    class _FakeStream:
        def wait_event(self, _ev) -> None:
            pass

        def wait_stream(self, _other) -> None:
            pass

    class _FakeTensor:
        def __init__(self, total_elems: int, ptr: int) -> None:
            self.dtype = torch.bfloat16
            self._total_elems = total_elems
            self._ptr = ptr

        def element_size(self) -> int:
            return 2

        def numel(self) -> int:
            return self._total_elems

        def data_ptr(self) -> int:
            return self._ptr

    main_stream = _FakeStream()
    copy_stream = _FakeStream()
    flag_stream = _FakeStream()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev=None: main_stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: nullcontext())
    monkeypatch.setattr(torch.cuda, "set_device", lambda dev=None: None)

    def _run_case(shard_bytes: int, *, use_memop: bool) -> tuple[int, int]:
        quant_calls = 0
        copy_calls = 0

        def _count_quant(*_a) -> None:
            nonlocal quant_calls
            quant_calls += 1

        def _count_copy(_dst, _src, nbytes) -> None:
            nonlocal copy_calls
            if nbytes > 4:
                copy_calls += 1

        ch = object.__new__(pcie_dma.PCIeDmaAllReduce)
        ch.world_size = 4
        ch.rank = 0
        ch.device = torch.device("cpu")
        ch._closed = False
        ch._fp8 = "i8_ring"
        ch._fp8_stage = SimpleNamespace(data_ptr=lambda: 0x30000000)
        ch._fp8_stage_stride = 0x2000000
        ch._pieces_override = 0
        ch._use_memop_sync = use_memop
        ch._copy_stream = copy_stream
        ch._flag_stream = flag_stream
        ch._input_ready = _FakeEvent()
        ch._ag_ready = _FakeEvent()
        ch._piece_events = [_FakeEvent() for _ in range(pcie_dma.MAX_PIECES)]
        ch._a2a_qdone = [_FakeEvent() for _ in range(pcie_dma.MAX_PIECES)]
        ch._sent_events = [_FakeEvent() for _ in range(pcie_dma.FLAG_SLOTS)]
        ch._copied_events = [_FakeEvent() for _ in range(pcie_dma.FLAG_SLOTS)]
        ch._const_one = SimpleNamespace(data_ptr=lambda: 0x40000000)
        ch._ar_scratch_ptr = lambda owner, step: 0x10000000 + owner * 0x100000 + step
        ch._flag_ptr = lambda r, s: 0x20000000 + r * 0x1000 + s * 128
        ch._send_counter_ptr = lambda s: 0x21000000 + s * 4
        ch._wait_flags = lambda _slots, _memop: None
        ch._finish_done_barrier = lambda *a, **k: None
        ch._kernels = SimpleNamespace(
            dma_copy=_count_copy,
            dma_set_flag=lambda *_a: None,
            dma_quant_i8=_count_quant,
            dma_dequant_store_i8=lambda *_a: None,
            dma_dequant_add_quant_i8=lambda *_a: None,
        )

        shard_elems = shard_bytes // 2
        inp = _FakeTensor(4 * shard_elems, 0x10000000)
        out = _FakeTensor(4 * shard_elems, 0x18000000)
        ch._run_prepared_ring(inp, out)
        return quant_calls, copy_calls

    cutoff = pcie_dma._MEMOP_COMPRESSED_SINGLE_PIECE_MAX_BYTES
    assert cutoff == 16 << 20
    # At the 16 MiB boundary: memop compressed ring clamps pieces=2 -> pieces=1.
    assert _run_case(cutoff, use_memop=True) == (1, 6)
    # Just above 16 MiB (divisible by 2 * 128 * 2 = 512 bytes): retains pieces=2.
    assert _run_case(cutoff + 512, use_memop=True) == (2, 12)
    # Non-memop compressed ring does not apply the single-piece clamp at 16 MiB.
    assert _run_case(cutoff, use_memop=False) == (2, 12)


def test_dma_codec_and_non_codec_grid_clamping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify codec/RMS grids clamp to active SMs up to 188 while non-codec dma_add stays capped at 64."""
    assert dk._MAX_GRID == 64
    assert dk._CODEC_MAX_GRID == 188

    for active_sms, expected_cap in ((24, 24), (48, 48), (170, 170), (256, 188)):
        monkeypatch.setattr(dk, "get_active_sm_count", lambda sms=active_sms: sms)
        assert dk._grid_for_quant_blocks(10000) == expected_cap
        assert dk._grid_for_accum_blocks(10000) == expected_cap
        assert dk._grid_for_rms_rows(10000) == expected_cap
        # Non-codec _grid_for_packs remains capped at _MAX_GRID = 64.
        assert dk._grid_for_packs(100000) == 64

    # Small/medium A2A accumulation divides by _WARPS_PER_CTA (8), while sub-warp codecs divide by 16.
    monkeypatch.setattr(dk, "get_active_sm_count", lambda: 188)
    assert dk._grid_for_quant_blocks(32) == 2
    assert dk._grid_for_accum_blocks(32) == 4
    assert dk._grid_for_rms_rows(17) == 17

    # End-to-end check that DmaKernels.dma_add launches with grid <= 64 even on 188-SM GPUs.
    recorded_grids: list[int] = []
    monkeypatch.setattr(dk, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(dk, "_ptr", lambda dtype, addr, align: addr)
    kernels = dk.DmaKernels(ipc=None)
    kernels.install(
        dk.DmaLaunchers(
            set_flag=lambda *a: None,
            wait_flag=lambda *a: None,
            add=(lambda _d, _a, _b, _w, _p, grid, _s: recorded_grids.append(int(grid)),)
            * 3,
            wait_add=(),
        )
    )
    large_bf16_elems = 512 * 256 * 8
    kernels.dma_add(0x1000, 0x2000, 0x3000, large_bf16_elems, 0)
    assert recorded_grids == [64]


def test_dma_fused_add_rms_norm_alignment_aliasing_and_eps_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify 16B alignment, 4B payload/scale alignment across all codecs, aliasing, eps >= 0, and compressed-ring guards."""
    monkeypatch.setattr(dk, "current_cuda_stream", lambda: 0)
    launched: list[tuple[int, int]] = []
    kernels = dk.DmaKernels(ipc=None)
    kernels.install(
        dk.DmaLaunchers(
            set_flag=lambda *a: None,
            wait_flag=lambda *a: None,
            add=(),
            wait_add=(),
            dequant_add_rms_norm_rbw_false=lambda *a: launched.append(
                (0, int(a[5]._pointer))
            ),
            dequant_add_rms_norm_rbw_true=lambda *a: launched.append(
                (1, int(a[5]._pointer))
            ),
        )
    )

    # Misaligned 16-byte BF16 pointers raise ValueError.
    for idx, label in ((0, "res_out"), (1, "norm_out"), (2, "residual"), (3, "weight")):
        ptrs = [0x1000, 0x2000, 0x3000, 0x4000, 0x5000, 0x6000]
        ptrs[idx] += 2
        with pytest.raises(ValueError, match=f"16-byte aligned {label}"):
            kernels.dma_dequant_add_rms_norm_i8(*ptrs, 4, 128, 1e-5, True)

    # Misaligned 4-byte payload or scales raise ValueError across all codecs (e4m3, i8, mx).
    for fn in (
        kernels.dma_dequant_add_rms_norm,
        kernels.dma_dequant_add_rms_norm_i8,
        kernels.dma_dequant_add_rms_norm_mx,
    ):
        with pytest.raises(ValueError, match="4-byte aligned payload"):
            fn(0x1000, 0x2000, 0x3000, 0x4000, 0x5002, 0x6000, 4, 128, 1e-5, True)
        with pytest.raises(ValueError, match="4-byte aligned scales"):
            fn(0x1000, 0x2000, 0x3000, 0x4000, 0x5000, 0x6001, 4, 128, 1e-5, True)

    # Valid aligned pointers succeed through real (unmocked) dk._ptr for all codecs.
    for fn in (
        kernels.dma_dequant_add_rms_norm,
        kernels.dma_dequant_add_rms_norm_i8,
        kernels.dma_dequant_add_rms_norm_mx,
    ):
        fn(0x1000, 0x2000, 0x3000, 0x4000, 0x5000, 0x6000, 4, 128, 1e-5, False)
    assert launched == [(0, 0x6000), (0, 0x6000), (0, 0x6000)]

    # Negative / non-finite eps rejected.
    for bad_eps in (-1e-5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="finite non-negative eps"):
            kernels.dma_dequant_add_rms_norm_i8(
                0x1000, 0x2000, 0x3000, 0x4000, 0x5000, 0x6000, 4, 128, bad_eps, True
            )

    # Runtime-level validation in _run_prepared_fused_add_rms_norm.
    monkeypatch.setattr(torch.cuda, "set_device", lambda dev=None: None)
    ch = object.__new__(pcie_dma.PCIeDmaAllReduce)
    ch.world_size = 4
    ch.rank = 0
    ch.device = torch.device("cpu")
    ch._closed = False
    ch.all_reduce_capable = True
    ch.max_bytes = 64 << 20
    ch.min_bytes = 0
    ch.all_reduce_max_bytes = 64 << 20
    ch.shard_capacity = 16 << 20
    ch._fp8 = "i8_ring"
    ch._fp8_stage = torch.empty(4 * 8192, dtype=torch.uint8)
    ch._fp8_stage_stride = 8192
    ch._pieces_override = 1
    ch._use_memop_sync = True
    called_ring: list[object] = []
    ch._run_prepared_ring = lambda inp, out, *, fused_rms=None: called_ring.append(
        fused_rms
    )
    state = SimpleNamespace(require_runtime=lambda _r: None)

    # Build guaranteed 16-byte aligned base buffers and 2-byte-shifted misaligned views.
    def _aligned_bf16(shape: tuple[int, ...]) -> tuple[torch.Tensor, torch.Tensor]:
        numel = 1
        for d in shape:
            numel *= d
        raw = torch.empty(numel + 16, dtype=torch.bfloat16)
        offset_elems = ((16 - (raw.data_ptr() % 16)) % 16) // 2
        aligned = raw[offset_elems : offset_elems + numel].view(*shape)
        misaligned = raw[offset_elems + 1 : offset_elems + 1 + numel].view(*shape)
        assert aligned.data_ptr() % 16 == 0
        assert misaligned.data_ptr() % 16 != 0
        return aligned, misaligned

    inp, _ = _aligned_bf16((8, 128))
    res, res_bad = _aligned_bf16((8, 128))
    out, out_bad = _aligned_bf16((8, 128))
    res_out, res_out_bad = _aligned_bf16((8, 128))
    weight, weight_bad = _aligned_bf16((128,))

    with pytest.raises(ValueError, match="finite and non-negative"):
        ch._run_prepared_fused_add_rms_norm(
            inp,
            res,
            weight,
            -1e-6,
            out=out,
            residual_out=res_out,
            round_before_weight=False,
            state=state,
        )
    with pytest.raises(ValueError, match="16-byte aligned"):
        ch._run_prepared_fused_add_rms_norm(
            inp,
            res_bad,
            weight,
            1e-5,
            out=out,
            residual_out=res_out,
            round_before_weight=False,
            state=state,
        )
    with pytest.raises(ValueError, match="16-byte aligned"):
        ch._run_prepared_fused_add_rms_norm(
            inp,
            res,
            weight,
            1e-5,
            out=out_bad,
            residual_out=res_out,
            round_before_weight=False,
            state=state,
        )
    with pytest.raises(ValueError, match="16-byte aligned"):
        ch._run_prepared_fused_add_rms_norm(
            inp,
            res,
            weight,
            1e-5,
            out=out,
            residual_out=res_out_bad,
            round_before_weight=False,
            state=state,
        )
    with pytest.raises(ValueError, match="16-byte aligned"):
        ch._run_prepared_fused_add_rms_norm(
            inp,
            res,
            weight_bad,
            1e-5,
            out=out,
            residual_out=res_out,
            round_before_weight=False,
            state=state,
        )

    # Aliasing checks: out overlapping residual_out, out overlapping residual, partial residual_out/residual.
    with pytest.raises(ValueError, match="out and residual_out must not overlap"):
        ch._run_prepared_fused_add_rms_norm(
            inp,
            res,
            weight,
            1e-5,
            out=res_out,
            residual_out=res_out,
            round_before_weight=False,
            state=state,
        )
    with pytest.raises(ValueError, match="out must not overlap residual"):
        ch._run_prepared_fused_add_rms_norm(
            inp,
            res,
            weight,
            1e-5,
            out=res,
            residual_out=res_out,
            round_before_weight=False,
            state=state,
        )
    slab, _ = _aligned_bf16((10, 128))
    with pytest.raises(ValueError, match="may only alias residual exactly"):
        ch._run_prepared_fused_add_rms_norm(
            inp,
            slab[:8],
            weight,
            1e-5,
            out=out,
            residual_out=slab[2:10],
            round_before_weight=False,
            state=state,
        )

    # Exact in-place residual_out == residual is allowed and returns (out, residual).
    got_out, got_res_out = ch._run_prepared_fused_add_rms_norm(
        inp,
        res,
        weight,
        1e-5,
        out=out,
        residual_out=res,
        round_before_weight=True,
        state=state,
    )
    assert got_out is out and got_res_out is res
    assert len(called_ring) == 1

    # Local guard inside _run_prepared_ring rejects fused_rms when not on a compressed ring.
    ch_non_ring = object.__new__(pcie_dma.PCIeDmaAllReduce)
    ch_non_ring.world_size = 4
    ch_non_ring.rank = 0
    ch_non_ring.device = torch.device("cpu")
    ch_non_ring._fp8 = "i8"
    ch_non_ring._pieces_override = 1
    ch_non_ring._use_memop_sync = True
    ch_non_ring._kernels = SimpleNamespace(
        dma_quant_i8=lambda *a: None,
        dma_dequant_store_i8=lambda *a: None,
        dma_dequant_add_quant_i8=lambda *a: None,
        dma_dequant_add_rms_norm_i8=lambda *a: None,
    )
    with pytest.raises(ValueError, match="compressed ring"):
        ch_non_ring._run_prepared_ring(
            inp,
            res_out,
            fused_rms=(res, weight, res_out, out, 1e-5, False),
        )

    # Verify _prime_prepared primes _dequant_add_rms_norm at the exact 512-byte stage floor.
    primed_rms: list[tuple[object, ...]] = []
    stage_raw = torch.empty(512 + 16, dtype=torch.uint8)
    stage_off = (16 - (stage_raw.data_ptr() % 16)) % 16
    stage_512 = stage_raw[stage_off : stage_off + 512]
    stage_base = stage_512.data_ptr()
    assert stage_base % 16 == 0
    monkeypatch.setattr(torch.cuda, "device", lambda _d: nullcontext())
    monkeypatch.setattr(
        torch.cuda,
        "current_stream",
        lambda _d=None: SimpleNamespace(synchronize=lambda: None),
    )
    ch_prime = object.__new__(pcie_dma.PCIeDmaAllReduce)
    ch_prime.world_size = 2
    ch_prime.rank = 0
    ch_prime.device = torch.device("cpu")
    ch_prime._use_memop_sync = False
    ch_prime._fp8 = "i8_ring"
    ch_prime._fp8_stage = stage_512
    ch_prime._flag_ptr = lambda _r, _s: 0x10000
    ch_prime._send_counter_ptr = lambda _s: 0x20000
    ch_prime._wait_counter_ptr = lambda _s: 0x30000
    ch_prime._wait_done_ptr = lambda _s: 0x40000
    ch_prime._kernels = SimpleNamespace(
        install=lambda _l: None,
        dma_set_flag=lambda *_a: None,
        dma_wait_flag=lambda *_a: None,
        dma_copy=lambda *_a: None,
        dma_sm_copy=lambda *_a: None,
        dma_add=lambda *_a, **_k: None,
        dma_add3=lambda *_a: None,
        _quant=lambda *_a: None,
        _dequant_store=lambda *_a: None,
        _dequant_add_quant=lambda *_a: None,
        _dequant_add_rms_norm=lambda *a: primed_rms.append(a),
    )
    ch_prime._prime_prepared(
        SimpleNamespace(require_runtime=lambda _r: None, launchers=None)
    )
    assert len(primed_rms) == 2
    assert [call[-1] for call in primed_rms] == [False, True]
    for call in primed_rms:
        codec_arg, res_out_p, norm_out_p, res_p, w_p, pay_p, sc_p, r_arg, h_arg = call[
            :9
        ]
        assert codec_arg == "i8"
        assert r_arg == 1 and h_arg == pcie_dma.FP8_QUANT_BLOCK
        assert res_out_p % 16 == 0 and norm_out_p % 16 == 0
        assert res_p % 16 == 0 and w_p % 16 == 0
        assert pay_p % 4 == 0 and sc_p % 4 == 0
        assert res_out_p != norm_out_p
        assert stage_base <= res_out_p and norm_out_p + 256 <= stage_base + 512
        assert stage_base <= pay_p and sc_p + 4 <= stage_base + 512


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_dcp_kv_reconstruct_emits_nanosleep_and_zero_local_cuobjdump(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("cutlass")
    from b12x._lib import compiler as b12x_compiler
    from b12x.comm.pcie import _dcp_kv_reconstruct_cute as recon
    from tests.experimental.b12x.test_sm120_decode_pdl import (
        _extract_em_cuda_cubins,
        _find_cuobjdump,
    )

    cuobjdump = _find_cuobjdump()
    if cuobjdump is None:
        pytest.skip("cuobjdump not available")

    with tempfile.TemporaryDirectory() as td:
        monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", td)
        b12x_compiler.clear_compile_cache()
        recon._get_compiled_dcp_kv_reconstruct.cache_clear()
        torch.cuda.set_device(0)
        recon._get_compiled_dcp_kv_reconstruct(world_size=4, rank=0)

        checked = 0
        for obj_path in sorted(pathlib.Path(td).rglob("*.o")):
            for idx, cubin in enumerate(_extract_em_cuda_cubins(obj_path)):
                cp = pathlib.Path(td) / f"{obj_path.stem}_{idx}.cubin"
                cp.write_bytes(cubin)
                res = subprocess.check_output(
                    [cuobjdump, "--dump-resource-usage", str(cp)], text=True
                )
                if "DCPKVReconstructLaunch" in res:
                    checked += 1
                    m_local = re.search(r"LOCAL:(\d+)", res)
                    assert m_local is not None and int(m_local.group(1)) == 0, res
                    sass = subprocess.check_output(
                        [cuobjdump, "--dump-sass", str(cp)], text=True
                    )
                    assert "NANOSLEEP" in sass, (
                        "expected NANOSLEEP in DCPKVReconstruct SASS"
                    )
        assert checked >= 1, "expected DCPKVReconstructLaunch cubin"
