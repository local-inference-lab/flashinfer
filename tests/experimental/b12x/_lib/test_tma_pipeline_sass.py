"""SM120/SM121 SASS scoreboard guard for TMA consumer_release (SYNCS.ARRIVE).

Decodes the 64-bit upper control word from ``nvdisasm -hex`` output:
  - ``wr_bar = (hi >> 46) & 0x7`` (0..5 sets write dependency barrier; 7 = none)
  - ``rd_bar = (hi >> 49) & 0x7`` (0..5 sets read dependency barrier; 7 = none)
  - ``wait_mask = (hi >> 52) & 0x3F`` (bit ``b`` waits on barrier ``b``)

Using a per-function CFG forward dataflow pass, verifies that no consumer
``SYNCS.ARRIVE.TRANS64.A1T0`` executes while generic-proxy SMEM loads
(``LDSM*``/``LDS*``) remain unfenced or have undrained write scoreboards, or
while a preceding ``FENCE.VIEW.ASYNC.S`` scoreboard remains undrained.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile

import pytest

from ..conftest import require_b12x

_EM_CUDA = 190
_FUNC_RE = re.compile(r"^\s*\.section\s+\.text\.([^\s,]+)")
_LABEL_RE = re.compile(r"^\s*(\.L_[A-Za-z0-9_]+)\s*:")
_INST_RE = re.compile(
    r"/\*\s*([0-9a-fA-F]+)\s*\*/\s+(.+?);\s*/\*\s*0x([0-9a-fA-F]{16})\s*\*/"
)
_HI_RE = re.compile(r"/\*\s*0x([0-9a-fA-F]{16})\s*\*/")
_PRED_RE = re.compile(r"^@!?U?P\d+\s+")
_BRA_TARGET_RE = re.compile(r"\b(\.L_[A-Za-z0-9_]+)\b")
_DEPBAR_SB_RE = re.compile(r"\bSB([0-5])\b")


@dataclass(frozen=True)
class SassInstruction:
    pc: int
    text: str
    opcode: str
    predicated: bool
    wr_bar: int
    rd_bar: int
    wait_mask: int
    branch_target: str | None = None


@dataclass(frozen=True)
class SassScoreboardHazard:
    function: str
    pc: int
    instruction: str
    wait_mask: int
    inflight_smem_bars: int
    inflight_fence_bars: int
    unfenced_smem: bool


def decode_sm120_control_word(hi: int) -> tuple[int, int, int]:
    """Return ``(wr_bar, rd_bar, wait_mask)`` from the upper 64-bit SM120 word."""
    wr_bar = (hi >> 46) & 0x7
    rd_bar = (hi >> 49) & 0x7
    wait_mask = (hi >> 52) & 0x3F
    return wr_bar, rd_bar, wait_mask


def extract_embedded_cubins(blob: bytes) -> list[bytes]:
    """Extract embedded CUDA ELF cubins (EM_CUDA) from an object file or cubin."""
    cubins: list[bytes] = []
    pos = 0
    while True:
        idx = blob.find(b"\x7fELF", pos)
        if idx < 0:
            break
        if idx + 20 <= len(blob):
            e_machine = struct.unpack_from("<H", blob, idx + 18)[0]
            if e_machine == _EM_CUDA:
                cubins.append(blob[idx:])
                break
        pos = idx + 4
    return cubins


def disassemble_cubin_hex(cubin: bytes) -> str:
    nvdisasm = shutil.which("nvdisasm")
    if nvdisasm is None:
        raise FileNotFoundError("nvdisasm not found on PATH")
    with tempfile.NamedTemporaryFile(suffix=".cubin") as tmp:
        tmp.write(cubin)
        tmp.flush()
        return subprocess.check_output(
            [nvdisasm, "-hex", tmp.name],
            text=True,
            stderr=subprocess.DEVNULL,
        )


def _parse_functions(
    disasm: str,
) -> list[tuple[str, list[SassInstruction], dict[str, int]]]:
    functions: list[tuple[str, list[SassInstruction], dict[str, int]]] = []
    cur_name = "<default>"
    cur_insts: list[SassInstruction] = []
    cur_labels: dict[str, int] = {}
    lines = disasm.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        fm = _FUNC_RE.match(line)
        if fm:
            if cur_insts:
                functions.append((cur_name, cur_insts, cur_labels))
            cur_name = fm.group(1)
            cur_insts = []
            cur_labels = {}
            i += 1
            continue
        lm = _LABEL_RE.match(line)
        if lm:
            cur_labels[lm.group(1)] = len(cur_insts)
            i += 1
            continue
        im = _INST_RE.search(line)
        if im:
            pc = int(im.group(1), 16)
            text = im.group(2).strip()
            hi = 0
            if i + 1 < len(lines):
                hm = _HI_RE.search(lines[i + 1])
                if hm:
                    hi = int(hm.group(1), 16)
                    i += 1
            wr_bar, rd_bar, wait_mask = decode_sm120_control_word(hi)
            pm = _PRED_RE.match(text)
            predicated = pm is not None
            body = text[pm.end() :] if pm else text
            opcode = body.split(None, 1)[0]
            target = None
            if opcode.startswith("BRA"):
                tm = _BRA_TARGET_RE.search(body)
                if tm:
                    target = tm.group(1)
            cur_insts.append(
                SassInstruction(
                    pc=pc,
                    text=text,
                    opcode=opcode,
                    predicated=predicated,
                    wr_bar=wr_bar,
                    rd_bar=rd_bar,
                    wait_mask=wait_mask,
                    branch_target=target,
                )
            )
        i += 1
    if cur_insts:
        functions.append((cur_name, cur_insts, cur_labels))
    return functions


def _is_generic_smem_load(opcode: str) -> bool:
    return (
        opcode == "LDSM"
        or opcode.startswith("LDSM.")
        or opcode == "LDS"
        or opcode.startswith("LDS.")
    )


def _is_consumer_syncs_arrive(opcode: str) -> bool:
    return opcode.startswith("SYNCS.ARRIVE") and ".A1T0" in opcode


def _is_async_shared_fence(opcode: str) -> bool:
    return opcode.startswith("FENCE.VIEW.ASYNC.S")


def _depbar_drained_mask(inst: SassInstruction) -> int:
    if not inst.opcode.startswith("DEPBAR"):
        return 0
    if "0x0" not in inst.text and ", 0" not in inst.text:
        return 0
    m = _DEPBAR_SB_RE.search(inst.text)
    return (1 << int(m.group(1))) if m else 0


def audit_disassembly_for_unfenced_syncs_arrive(
    disasm: str,
) -> tuple[int, list[SassScoreboardHazard]]:
    """Audit ``nvdisasm -hex`` text.

    Returns ``(consumer_arrive_count, hazards)`` across all functions.
    """
    total_arrives = 0
    hazards: list[SassScoreboardHazard] = []

    for func_name, insts, labels in _parse_functions(disasm):
        n = len(insts)
        if n == 0:
            continue
        # Count consumer arrives in this function.
        arrive_indices = [
            idx
            for idx, inst in enumerate(insts)
            if _is_consumer_syncs_arrive(inst.opcode)
        ]
        total_arrives += len(arrive_indices)
        if not arrive_indices:
            continue

        # Build basic-block boundaries.
        leaders: set[int] = {0}
        for target_idx in labels.values():
            if 0 <= target_idx < n:
                leaders.add(target_idx)
        for idx, inst in enumerate(insts):
            if inst.opcode.startswith(("BRA", "EXIT", "RET", "BRX")):
                if idx + 1 < n:
                    leaders.add(idx + 1)
                if inst.branch_target and inst.branch_target in labels:
                    t = labels[inst.branch_target]
                    if 0 <= t < n:
                        leaders.add(t)

        sorted_leaders = sorted(leaders)
        block_of = {start: bi for bi, start in enumerate(sorted_leaders)}
        blocks: list[tuple[int, int]] = []
        for bi, start in enumerate(sorted_leaders):
            end = sorted_leaders[bi + 1] if bi + 1 < len(sorted_leaders) else n
            blocks.append((start, end))

        succs: list[list[int]] = [[] for _ in blocks]
        for bi, (start, end) in enumerate(blocks):
            last = insts[end - 1]
            if last.opcode.startswith(("EXIT", "RET")):
                continue
            if last.opcode.startswith("BRA"):
                if last.branch_target and last.branch_target in labels:
                    t = labels[last.branch_target]
                    if t in block_of:
                        succs[bi].append(block_of[t])
                if last.predicated and end in block_of:
                    succs[bi].append(block_of[end])
            else:
                if end in block_of:
                    succs[bi].append(block_of[end])

        # Forward dataflow over abstract state:
        #   (inflight_smem_bars: int, fence_bars: int, unfenced_smem: bool,
        #    fence_covers: tuple[int, ...])  # 6 entries, bitmask covered by fence bar b
        empty_covers = (0, 0, 0, 0, 0, 0)
        init_state = (0, 0, False, empty_covers)

        def _join(s1, s2):
            if s1 is None:
                return s2
            smem1, fence1, unf1, cov1 = s1
            smem2, fence2, unf2, cov2 = s2
            # Intersection for fence_covers is sound (only guaranteed-covered bits).
            cov = tuple(
                (cov1[b] & cov2[b])
                if ((fence1 & (1 << b)) and (fence2 & (1 << b)))
                else (cov1[b] if (fence1 & (1 << b)) else cov2[b])
                for b in range(6)
            )
            return (smem1 | smem2, fence1 | fence2, unf1 or unf2, cov)

        in_state: list[tuple[int, int, bool, tuple[int, ...]] | None] = [None] * len(
            blocks
        )
        in_state[0] = init_state
        worklist: deque[int] = deque([0])

        def _step_block(
            bi: int, state, record_hazards: dict[int, SassScoreboardHazard] | None
        ):
            smem_bars, fence_bars, unfenced_smem, fence_covers = state
            covers = list(fence_covers)
            start, end = blocks[bi]
            for idx in range(start, end):
                inst = insts[idx]
                drained = inst.wait_mask | _depbar_drained_mask(inst)
                if drained:
                    smem_bars &= ~drained
                    for b in range(6):
                        bit = 1 << b
                        if (drained & bit) and (fence_bars & bit):
                            smem_bars &= ~covers[b]
                            covers[b] = 0
                    fence_bars &= ~drained

                if _is_consumer_syncs_arrive(inst.opcode):
                    if record_hazards is not None and (
                        smem_bars != 0 or fence_bars != 0 or unfenced_smem
                    ):
                        record_hazards[inst.pc] = SassScoreboardHazard(
                            function=func_name,
                            pc=inst.pc,
                            instruction=inst.text,
                            wait_mask=inst.wait_mask,
                            inflight_smem_bars=smem_bars,
                            inflight_fence_bars=fence_bars,
                            unfenced_smem=unfenced_smem,
                        )
                elif _is_generic_smem_load(inst.opcode):
                    unfenced_smem = True
                    if 0 <= inst.wr_bar <= 5:
                        smem_bars |= 1 << inst.wr_bar
                elif _is_async_shared_fence(inst.opcode):
                    unfenced_smem = False
                    if 0 <= inst.wr_bar <= 5:
                        covers[inst.wr_bar] = smem_bars
                        fence_bars |= 1 << inst.wr_bar
                    else:
                        smem_bars = 0
                elif 0 <= inst.wr_bar <= 5:
                    # Non-SMEM / non-fence instruction reusing scoreboard wr_bar.
                    bit = 1 << inst.wr_bar
                    fence_bars &= ~bit
                    covers[inst.wr_bar] = 0
            return (smem_bars, fence_bars, unfenced_smem, tuple(covers))

        while worklist:
            bi = worklist.popleft()
            st = in_state[bi]
            assert st is not None
            out_st = _step_block(bi, st, record_hazards=None)
            for nxt in succs[bi]:
                merged = _join(in_state[nxt], out_st)
                if merged != in_state[nxt]:
                    in_state[nxt] = merged
                    worklist.append(nxt)

        func_hazards: dict[int, SassScoreboardHazard] = {}
        for bi, st in enumerate(in_state):
            if st is not None:
                _step_block(bi, st, record_hazards=func_hazards)
        hazards.extend(func_hazards.values())

    return total_arrives, hazards


def audit_object_file_for_unfenced_syncs_arrive(
    obj_path: Path,
) -> tuple[int, list[SassScoreboardHazard]]:
    """Extract embedded cubin(s) from a compiled ``.o`` or ``.cubin`` and audit SASS."""
    cubins = extract_embedded_cubins(obj_path.read_bytes())
    assert cubins, f"No embedded EM_CUDA cubin found in {obj_path}"
    total_arrives = 0
    all_hazards: list[SassScoreboardHazard] = []
    for cubin in cubins:
        arrives, hazards = audit_disassembly_for_unfenced_syncs_arrive(
            disassemble_cubin_hex(cubin)
        )
        total_arrives += arrives
        all_hazards.extend(hazards)
    return total_arrives, all_hazards


# ---------------------------------------------------------------------------
# Pure-CPU unit tests for the SM120 SASS scoreboard decoder and CFG tracker
# ---------------------------------------------------------------------------


def _make_hi(wr: int = 7, rd: int = 7, wait: int = 0) -> str:
    val = ((wait & 0x3F) << 52) | ((rd & 0x7) << 49) | ((wr & 0x7) << 46)
    return f"0x{val:016x}"


def test_sass_decoder_catches_unfenced_ldsm_before_syncs_arrive() -> None:
    # Exact SM120 SASS pattern observed before fence_view_async_shared():
    # 4 LDSM scoreboards (0, 1, 2, 4) in flight when SYNCS.ARRIVE fires with wait=0x00.
    disasm = f"""
        .section .text.unfenced_kernel,"ax",@progbits
        /*09f0*/ LDSM.16.M88.4 R28, [R28] ; /* 0x0000000000000000 */
                 /* {_make_hi(wr=1, rd=7, wait=0x00)} */
        /*0a30*/ LDSM.16.M88.4 R80, [R97+0x800] ; /* 0x0000000000000000 */
                 /* {_make_hi(wr=2, rd=7, wait=0x00)} */
        /*0a90*/ LDSM.16.M88.4 R84, [R97+0x1000] ; /* 0x0000000000000000 */
                 /* {_make_hi(wr=0, rd=7, wait=0x00)} */
        /*0af0*/ LDSM.16.M88.4 R88, [R97+0x1800] ; /* 0x0000000000000000 */
                 /* {_make_hi(wr=4, rd=3, wait=0x00)} */
        /*0b00*/ @!P0 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [R124+URZ+0x10], RZ ; /* 0x0000000000000000 */
                 /* {_make_hi(wr=7, rd=5, wait=0x00)} */
        /*0b10*/ EXIT ; /* 0x0000000000000000 */
                 /* {_make_hi()} */
    """
    arrives, hazards = audit_disassembly_for_unfenced_syncs_arrive(disasm)
    assert arrives == 1
    assert len(hazards) == 1
    h = hazards[0]
    assert h.pc == 0x0B00
    assert h.wait_mask == 0x00
    assert h.inflight_smem_bars == ((1 << 0) | (1 << 1) | (1 << 2) | (1 << 4))
    assert h.unfenced_smem is True


def test_sass_decoder_accepts_fenced_syncs_arrive() -> None:
    # Exact SM120 SASS pattern generated by b12x._lib.pipeline.PipelineTmaAsync:
    # FENCE.VIEW.ASYNC.S sets wr=2 covering prior LDSMs, SYNCS.ARRIVE waits on 0x04.
    disasm = f"""
        .section .text.fenced_kernel,"ax",@progbits
        /*0be0*/ LDSM.16.M88.4 R36, [R67] ; /* 0x0000000000000000 */
                 /* {_make_hi(wr=7, rd=7, wait=0x00)} */
        /*0bf0*/ LDSM.16.M88.4 R40, [R69+0x1000] ; /* 0x0000000000000000 */
                 /* {_make_hi(wr=0, rd=7, wait=0x00)} */
        /*0c20*/ LDSM.16.M88.4 R24, [R69] ; /* 0x0000000000000000 */
                 /* {_make_hi(wr=1, rd=7, wait=0x00)} */
        /*0c30*/ MEMBAR.ALL.CTA ; /* 0x0000000000000000 */
                 /* {_make_hi(wr=7, rd=7, wait=0x00)} */
        /*0c40*/ FENCE.VIEW.ASYNC.S ; /* 0x0000000000000000 */
                 /* {_make_hi(wr=2, rd=7, wait=0x00)} */
        /*0c70*/ HMMA.16816.F32.BF16 R28, R36, R40, R28 ; /* 0x0000000000000000 */
                 /* {_make_hi(wr=7, rd=7, wait=0x01)} */
        /*0c90*/ @!P0 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR9+0x18], RZ ; /* 0x0000000000000000 */
                 /* {_make_hi(wr=7, rd=7, wait=0x04)} */
        /*0ca0*/ EXIT ; /* 0x0000000000000000 */
                 /* {_make_hi()} */
    """
    arrives, hazards = audit_disassembly_for_unfenced_syncs_arrive(disasm)
    assert arrives == 1
    assert hazards == []


def test_sass_decoder_respects_cfg_warp_split() -> None:
    # Consumer warp exits after LDSM; an unrelated producer/other warp arrives cleanly.
    disasm = f"""
        .section .text.split_warp,"ax",@progbits
        /*0010*/ @P0 BRA .L_x_prod ; /* 0x0000000000000000 */
                 /* {_make_hi()} */
        /*0020*/ LDSM.16.M88.4 R8, [R4] ; /* 0x0000000000000000 */
                 /* {_make_hi(wr=0)} */
        /*0030*/ EXIT ; /* 0x0000000000000000 */
                 /* {_make_hi()} */
    .L_x_prod:
        /*0040*/ SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR4], RZ ; /* 0x0000000000000000 */
                 /* {_make_hi(wait=0x00)} */
        /*0050*/ EXIT ; /* 0x0000000000000000 */
                 /* {_make_hi()} */
    """
    arrives, hazards = audit_disassembly_for_unfenced_syncs_arrive(disasm)
    assert arrives == 1
    assert hazards == []


# ---------------------------------------------------------------------------
# Live SM12x SASS scoreboard guard against compiled b12x TMA kernels
# ---------------------------------------------------------------------------


def test_compiled_b12x_tma_kernels_have_fenced_syncs_arrive_sass(
    monkeypatch, tmp_path
) -> None:
    device = require_b12x()
    if shutil.which("nvdisasm") is None:
        pytest.skip("nvdisasm not available on PATH")

    from b12x._lib import compiler as b12x_compiler
    from b12x.sequence.mtp_feedback import _cute_prefill

    cache_dir = tmp_path / "b12x_compile"
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(cache_dir))
    b12x_compiler.clear_compile_cache()
    try:
        # Compile the exact MTP prefill 64x64 TMA kernel that reproduced 20/20
        # silent corruption prior to unifying fenced PipelineTmaAsync.
        _cute_prefill.compile_mtp_prefill_bf16_gemm(
            64,
            2560,
            2560,
            streams=4,
            add_token_path=False,
            device=device,
        )
    finally:
        b12x_compiler.clear_compile_cache()

    obj_files = sorted(cache_dir.rglob("*.o"))
    assert obj_files, f"Expected compiled .o artifacts under {cache_dir}"

    total_arrives = 0
    all_hazards: list[tuple[Path, SassScoreboardHazard]] = []
    for obj in obj_files:
        arrives, hazards = audit_object_file_for_unfenced_syncs_arrive(obj)
        total_arrives += arrives
        all_hazards.extend((obj, h) for h in hazards)

    assert total_arrives > 0, (
        "Expected at least one consumer SYNCS.ARRIVE.TRANS64.A1T0 instruction"
    )
    assert not all_hazards, (
        "Detected unfenced/undrained SMEM scoreboards at SYNCS.ARRIVE:\n"
        + "\n".join(
            f"  {obj.name} {h.function}@0x{h.pc:x}: wait=0x{h.wait_mask:02x} "
            f"smem=0x{h.inflight_smem_bars:02x} fence=0x{h.inflight_fence_bars:02x} "
            f"unfenced={h.unfenced_smem} | {h.instruction}"
            for obj, h in all_hazards
        )
    )
