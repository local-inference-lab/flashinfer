"""CPU tests for single-file CuTe artifact validation and peer publication."""

from __future__ import annotations

import hashlib
import platform
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import _flashinfer_filelock as filelock
import pytest

from b12x.preparation import (
    CuTeArtifactCache,
    DetectedDevice,
    FrozenMapping,
    TuningCacheRequirement,
    TuningRequirement,
    cute_artifact_compatibility_key,
    extract_cute_program_keys,
)
from b12x.preparation.artifacts import is_valid_cute_key, is_valid_object_bytes


def _valid_elf_bytes(tag: bytes = b"fixture") -> bytes:
    return b"\x7fELF\x02\x01\x01\x00" + b"\x00" * 8 + tag


def _key(seed: str) -> str:
    return hashlib.sha256(seed.encode("utf-8")).hexdigest()


def test_key_and_object_validation():
    good_key = _key("valid")
    assert is_valid_cute_key(good_key)
    assert not is_valid_cute_key(good_key.upper())
    assert not is_valid_cute_key(good_key[:-1])
    assert not is_valid_cute_key("../" + "a" * 61)
    assert not is_valid_cute_key(123)

    assert is_valid_object_bytes(_valid_elf_bytes())
    assert not is_valid_object_bytes(b"")
    assert not is_valid_object_bytes("not-bytes")
    if sys.platform.startswith("linux"):
        assert not is_valid_object_bytes(b"not-an-elf-binary-payload")
        assert not is_valid_object_bytes(b"\x7fELFshort")


def test_publish_bytes_read_and_idempotent_non_overwrite(tmp_path):
    cache = CuTeArtifactCache(tmp_path)
    key = _key("kernel-a")
    payload = _valid_elf_bytes(b"kernel-a-body")
    digest = hashlib.sha256(payload).hexdigest()

    assert not cache.has(key)
    assert cache.size(key) is None
    assert cache.read(key) is None

    assert cache.publish_bytes(key, payload, expected_sha256=digest)
    assert cache.has(key)
    assert cache.size(key) == len(payload)
    assert cache.read(key) == payload
    assert cache.path(key, ".o") == tmp_path / key[:2] / f"{key}.o"

    # Second publication must not clobber an already-present local object.
    other = _valid_elf_bytes(b"different-body")
    assert cache.publish_bytes(
        key, other, expected_sha256=hashlib.sha256(other).hexdigest()
    )
    assert cache.read(key) == payload


def test_publish_bytes_rejects_corrupt_key_digest_and_header(tmp_path):
    cache = CuTeArtifactCache(tmp_path)
    key = _key("kernel-b")
    payload = _valid_elf_bytes(b"kernel-b-body")

    assert not cache.publish_bytes("bad-key", payload)
    assert not cache.publish_bytes(key, b"")
    assert not cache.publish_bytes(key, payload, expected_sha256="0" * 64)
    if sys.platform.startswith("linux"):
        assert not cache.publish_bytes(key, b"corrupt-non-elf-bytes-0123456789")
    assert not cache.has(key)
    assert not cache.path(key, ".o").exists()

    with pytest.raises(ValueError, match="invalid CuTe artifact path"):
        cache.path(key, ".json")
    with pytest.raises(ValueError, match="invalid CuTe artifact path"):
        cache.path("../" + "0" * 61, ".o")


def test_corrupt_non_empty_local_object_is_detected_and_repaired(tmp_path):
    cache = CuTeArtifactCache(tmp_path)
    key = _key("corrupt-local")
    object_path = cache.path(key, ".o")
    object_path.parent.mkdir(parents=True, exist_ok=True)
    valid_payload = _valid_elf_bytes(b"repaired-body")

    for corrupt in (b"bad", b"\x00" * 64, b"not-an-elf-object-header-bytes"):
        object_path.write_bytes(corrupt)
        if sys.platform.startswith("linux"):
            assert cache.size(key) is None
            assert not cache.has(key)
            assert cache.read(key) is None
            assert cache.publish_bytes(
                key,
                valid_payload,
                expected_sha256=hashlib.sha256(valid_payload).hexdigest(),
            )
            assert cache.has(key)
            assert cache.size(key) == len(valid_payload)
            assert cache.read(key) == valid_payload


def test_windows_coff_and_bigobj_validation_and_publish_fsync_mode(
    tmp_path, monkeypatch
):
    from b12x.preparation import artifacts

    monkeypatch.setattr(artifacts, "_is_linux", lambda: False)
    monkeypatch.setattr(artifacts, "_is_windows", lambda: True)

    # Standard COFF relocatable object headers (AMD64, ARM64, I386, SizeOfOptionalHeader=0).
    for machine in (0x8664, 0xAA64, 0x014C):
        coff = struct.pack("<HHIIIHH", machine, 1, 0, 0, 0, 0, 0) + b"\x00" * 12
        assert is_valid_object_bytes(coff)

    # Reject non-zero SizeOfOptionalHeader and unknown machine types.
    bad_opt = struct.pack("<HHIIIHH", 0x8664, 1, 0, 0, 0, 16, 0) + b"\x00" * 12
    bad_machine = struct.pack("<HHIIIHH", 0x1234, 1, 0, 0, 0, 0, 0) + b"\x00" * 12
    assert not is_valid_object_bytes(bad_opt)
    assert not is_valid_object_bytes(bad_machine)

    # BigObj COFF header (Sig1=0, Sig2=0xFFFF, Version=2, Machine=0x8664, ClassID).
    bigobj = (
        struct.pack("<HHHHI", 0x0000, 0xFFFF, 2, 0x8664, 0)
        + artifacts._COFF_BIGOBJ_CLASS_ID
        + b"\x00" * 28
    )
    assert len(bigobj) == 56
    assert is_valid_object_bytes(bigobj)

    # Reject malformed BigObj headers, zero-filled blobs, and arbitrary >=20-byte text.
    bad_bigobj_guid = struct.pack("<HHHHI", 0x0000, 0xFFFF, 2, 0x8664, 0) + b"\x00" * 44
    bad_bigobj_ver = (
        struct.pack("<HHHHI", 0x0000, 0xFFFF, 1, 0x8664, 0)
        + artifacts._COFF_BIGOBJ_CLASS_ID
        + b"\x00" * 28
    )
    assert not is_valid_object_bytes(bad_bigobj_guid)
    assert not is_valid_object_bytes(bad_bigobj_ver)
    assert not is_valid_object_bytes(bigobj[:40])
    assert not is_valid_object_bytes(b"\x00" * 24)
    assert not is_valid_object_bytes(b'{"error":"not a coff object"}')

    # Verify publish() opens staged file in "r+b" mode on Windows before os.fsync().
    cache = CuTeArtifactCache(tmp_path)
    key = _key("win-coff")
    observed_modes = []
    real_open = Path.open

    def tracking_open(self, mode="r", *args, **kwargs):
        if self.name == f"{key}.o" and self.parent != cache.path(key, ".o").parent:
            observed_modes.append(mode)
        return real_open(self, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", tracking_open)
    with cache.stage(key) as staged:
        (staged / f"{key}.o").write_bytes(bigobj)
        assert cache.publish(
            key, staged, expected_sha256=hashlib.sha256(bigobj).hexdigest()
        )
    assert "r+b" in observed_modes
    assert cache.has(key)
    assert cache.read(key) == bigobj


def test_publish_bytes_skips_without_blocking_when_local_compiler_holds_lock(tmp_path):
    cache = CuTeArtifactCache(tmp_path)
    key = _key("kernel-locked")
    payload = _valid_elf_bytes(b"peer-payload")
    lock_path = cache.path(key, ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)

    with lock_path.open("a") as held:
        filelock.lock(held.fileno())
        try:
            # Must fail non-blocking lock immediately and return False when absent.
            assert not cache.publish_bytes(key, payload)
            assert not cache.has(key)
        finally:
            filelock.unlock(held.fileno())

    # Once the local compiler releases the lock, publication succeeds.
    assert cache.publish_bytes(key, payload)
    assert cache.read(key) == payload


def test_stage_and_publish_single_file_object(tmp_path):
    cache = CuTeArtifactCache(tmp_path)
    key = _key("staged-kernel")
    payload = _valid_elf_bytes(b"staged-body")
    digest = hashlib.sha256(payload).hexdigest()

    with cache.stage(key) as staged:
        (staged / f"{key}.o").write_bytes(payload)
        assert not cache.publish(key, staged, expected_sha256="f" * 64)
        assert not cache.has(key)
        assert cache.publish(key, staged, expected_sha256=digest)

    assert cache.read(key) == payload


def test_compatibility_key_fails_closed_and_tracks_arch_sm_toolchain(monkeypatch):
    from b12x._lib import compiler

    state = {
        "enabled": True,
        "arch": ("sm_arch", (12, 1), 48),
        "toolchain": (("torch", "2.12"), ("cutlass_dsl", "4.3")),
        "machine": "aarch64",
    }
    monkeypatch.setattr(
        compiler, "_cute_compile_disk_cache_enabled", lambda: state["enabled"]
    )
    monkeypatch.setattr(
        compiler, "_device_arch_key", lambda ordinal=None: state["arch"]
    )
    monkeypatch.setattr(compiler, "_runtime_toolchain_key", lambda: state["toolchain"])
    monkeypatch.setattr(platform, "machine", lambda: state["machine"])

    baseline = cute_artifact_compatibility_key(0)
    assert is_valid_cute_key(baseline)
    assert (
        cute_artifact_compatibility_key(DetectedDevice(ordinal=0, identity=None))
        == baseline
    )
    assert (
        cute_artifact_compatibility_key(SimpleNamespace(type="cuda", index=0))
        == baseline
    )

    # CPU-only DetectedDevice or non-CUDA torch.device fails closed.
    assert (
        cute_artifact_compatibility_key(DetectedDevice(ordinal=None, identity=None))
        is None
    )
    assert (
        cute_artifact_compatibility_key(SimpleNamespace(type="cpu", index=None)) is None
    )
    assert cute_artifact_compatibility_key(-1) is None

    # Disabled disk cache fails closed.
    state["enabled"] = False
    assert cute_artifact_compatibility_key(0) is None
    state["enabled"] = True

    # Missing device arch probe fails closed.
    state["arch"] = None
    assert cute_artifact_compatibility_key(0) is None

    # Differing SM count, compute capability, toolchain, or CPU ISA changes digest.
    state["arch"] = ("sm_arch", (12, 1), 24)
    assert cute_artifact_compatibility_key(0) != baseline
    state["arch"] = ("sm_arch", (12, 0), 48)
    assert cute_artifact_compatibility_key(0) != baseline
    state["arch"] = ("sm_arch", (12, 1), 48)
    state["toolchain"] = (("torch", "2.12"), ("cutlass_dsl", "4.4"))
    assert cute_artifact_compatibility_key(0) != baseline
    state["toolchain"] = (("torch", "2.12"), ("cutlass_dsl", "4.3"))
    state["machine"] = "x86_64"
    assert cute_artifact_compatibility_key(0) != baseline


def test_extract_cute_program_keys_handles_requirements_and_cache_records():
    k1, k2, k3 = _key("k1"), _key("k2"), _key("k3")
    req = TuningRequirement(
        key="race-1",
        ranks=(0, 1),
        assignment=FrozenMapping({"x": 1}),
        latency_us=12.5,
        candidate_index=0,
        cute_programs=(k2, k1),
    )
    empty_req = TuningRequirement(
        key="race-2",
        ranks=(0, 1),
        assignment=None,
        latency_us=None,
        candidate_index=None,
    )
    assert extract_cute_program_keys((req, empty_req)) == tuple(sorted((k1, k2)))

    records = {
        "choice-a": {
            "programs": [
                ["cute", k3],
                ["triton", _key("triton-ignored")],
                ["cute", "not-a-valid-key"],
                ["cute", k1],
            ]
        },
        "choice-b": {"programs": []},
    }
    assert extract_cute_program_keys(records) == tuple(sorted((k1, k3)))

    cache_req = TuningCacheRequirement(
        ranks=(0, 1),
        identity=FrozenMapping({"schema_version": 23}),
        records=FrozenMapping(records),
    )
    assert extract_cute_program_keys((cache_req,)) == tuple(sorted((k1, k3)))


def test_peer_published_cute_object_avoids_recompilation_in_consolidate(
    tmp_path, monkeypatch
):
    from b12x._lib import compiler
    from b12x._lib.compile_plan import ProgramKey
    from b12x.preparation import PreparedCall
    from .test_defaults import contract
    from .test_session import _deterministic_timer, request, session

    _deterministic_timer(monkeypatch)
    cache_dirs = [tmp_path / "host0_cache", tmp_path / "host1_cache"]
    for directory in cache_dirs:
        directory.mkdir()

    active_root = {"path": cache_dirs[0]}
    monkeypatch.setattr(
        compiler, "_cute_compile_cache_dir", lambda: active_root["path"]
    )

    program_keys = {val: _key(f"candidate-{val}") for val in (1, 2)}
    compile_counts = {0: [], 1: []}

    def make_plan_request(rank_id: int):
        req = request(
            name="gemm-a",
            tuning=contract(values=(1, 2)),
            benchmark=lambda state: PreparedCall(
                run=lambda: state.value, produce=lambda: None
            ),
        )

        def fake_compile_jobs(config, _device):
            return (SimpleNamespace(width=config.width, rank_id=rank_id),)

        object.__setattr__(req.plan, "_compile_jobs", fake_compile_jobs)
        return req

    def fake_describe(job):
        key = program_keys[job.width]
        prog = ProgramKey(dialect="cute", key=key, name=f"k{job.width}")
        return SimpleNamespace(job=job, programs=frozenset((prog,)))

    def fake_compile_in_process(items):
        for item in items:
            job = item.job
            compile_counts[job.rank_id].append(job.width)
            key = program_keys[job.width]
            CuTeArtifactCache(cache_dirs[job.rank_id]).publish_bytes(
                key, _valid_elf_bytes(f"rank{job.rank_id}-w{job.width}".encode())
            )

    monkeypatch.setattr("b12x.preparation.session.describe_compilation", fake_describe)
    monkeypatch.setattr(
        "b12x.preparation.session.compile_in_process", fake_compile_in_process
    )

    # Candidate width=1 is tuned on rank 0 (faster); width=2 on rank 1.
    sessions = [
        session(tmp_path / f"sel{r}", compile_workers=0, prime=False) for r in (0, 1)
    ]
    for r, eng in enumerate(sessions):
        eng.configure_tuning_shard(r, (0, 1))

    try:
        jobs = [eng.begin((make_plan_request(r),)) for r, eng in enumerate(sessions)]
        states = [None, None]
        for r in (0, 1):
            active_root["path"] = cache_dirs[r]
            while True:
                states[r] = jobs[r].advance()
                if states[r].ready_cache is not None:
                    break
        snapshots = tuple(s.ready_cache for s in states)
        for r in (0, 1):
            active_root["path"] = cache_dirs[r]
            states[r] = jobs[r].advance(cache=snapshots)
            while not states[r].ready_tuning:
                states[r] = jobs[r].advance()

        # Determine winning rank and verify it recorded its CuTe program key.
        contrib0 = states[0].ready_tuning[0]
        contrib1 = states[1].ready_tuning[0]
        winner = min((contrib0, contrib1), key=lambda item: item.latency_us)
        winner_rank = 0 if winner is contrib0 else 1
        loser_rank = 1 - winner_rank
        winning_width = winner.assignment["width"]
        assert winner.cute_programs == (program_keys[winning_width],)
        assert compile_counts == {0: [1], 1: [2]}

        # Peer-transfer winner's .o from winner host to loser host before _consolidate.
        src_cache = CuTeArtifactCache(cache_dirs[winner_rank])
        dst_cache = CuTeArtifactCache(cache_dirs[loser_rank])
        for key in winner.cute_programs:
            assert not dst_cache.has(key)
            raw = src_cache.read(key)
            assert raw is not None
            assert dst_cache.publish_bytes(
                key, raw, expected_sha256=hashlib.sha256(raw).hexdigest()
            )

        # Resume _consolidate -> _install_obligation on both ranks.
        for r in (0, 1):
            active_root["path"] = cache_dirs[r]
            state = jobs[r].advance(tuning=(winner,))
            while not state.done:
                state = jobs[r].advance()

        # Loser rank installed winner's candidate with ZERO recompilation!
        assert compile_counts == {0: [1], 1: [2]}
    finally:
        for eng in sessions:
            eng.close()
