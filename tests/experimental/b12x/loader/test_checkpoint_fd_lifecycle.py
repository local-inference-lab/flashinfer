"""CPU unit tests for checkpoint session and shared-group file-descriptor teardown."""

from __future__ import annotations

from array import array
import errno
import os
import stat
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from b12x.loader._checkpoint import DirectWeightSession
from b12x.loader._shared_checkpoint import SharedReadGroup


def _stub_session(*, shared_read_group=None, files=()):
    session = object.__new__(DirectWeightSession)
    session.shared_read_group = shared_read_group
    session.records = array("Q", [1, 2, 3, 4, 5, 6, 7, 8])
    session.destinations = [object()]
    session.executor = object()
    session.transform_scratch = object()
    session.sources = {1: (object(), object())}
    session.files = list(files)
    session.file_identities = {fd: ("id", fd) for fd in files}
    session.reader = object()
    session.native = SimpleNamespace(direct_bytes=Mock())
    return session


def _stub_group(*, executor=None, owner_close=None, files=None, unsafe=False):
    group = object.__new__(SharedReadGroup)
    group.unsafe = unsafe
    group._initializer = None
    group._initialization = None
    group.executor = executor
    group.native = SimpleNamespace(
        owner_close=owner_close if owner_close is not None else Mock()
    )
    group.files = dict(files or {})
    group.device = 0
    group.rank = 0
    group.world_size = 1
    return group


def test_direct_session_close_closes_all_fds_when_shared_group_close_fails(monkeypatch):
    closed = []
    monkeypatch.setattr(os, "close", lambda fd: closed.append(fd))

    group = SimpleNamespace(
        failed=False,
        close=Mock(side_effect=RuntimeError("shared group teardown failed")),
    )
    session = _stub_session(shared_read_group=group, files=[101, 102, 103])

    with pytest.raises(RuntimeError, match="shared group teardown failed"):
        session._close()

    assert closed == [101, 102, 103]
    assert session.files == []
    assert session.file_identities == {}
    assert session.sources == {}
    assert session.destinations == []
    assert len(session.records) == 0
    assert session.executor is None
    assert session.transform_scratch is None
    assert session.reader is None

    # Retrying _close() after group recovers must never double-close any fd.
    group.close.side_effect = None
    session._close()
    assert closed == [101, 102, 103]


def test_direct_session_close_closes_remaining_fds_and_avoids_double_close(monkeypatch):
    closed = []

    def flaky_close(fd):
        closed.append(fd)
        if fd == 201:
            raise OSError(errno.EIO, "first fd failed")
        if fd == 203:
            raise OSError(errno.EBADF, "third fd failed")

    monkeypatch.setattr(os, "close", flaky_close)
    session = _stub_session(files=[201, 202, 203])

    with pytest.raises(OSError, match="first fd failed") as exc_info:
        session._close()

    assert closed == [201, 202, 203]
    assert session.files == []
    assert any("third fd failed" in note for note in exc_info.value.__notes__)

    # Retry must not double-close already-attempted descriptors.
    session._close()
    assert closed == [201, 202, 203]


def test_direct_session_close_preserves_group_error_and_notes_fd_close_error(
    monkeypatch,
):
    closed = []

    def flaky_close(fd):
        closed.append(fd)
        if fd == 302:
            raise OSError(errno.EIO, "fd 302 close error")

    monkeypatch.setattr(os, "close", flaky_close)
    group = SimpleNamespace(
        failed=False,
        close=Mock(side_effect=RuntimeError("group close primary error")),
    )
    session = _stub_session(shared_read_group=group, files=[301, 302, 303])

    with pytest.raises(RuntimeError, match="group close primary error") as exc_info:
        session._close()

    assert closed == [301, 302, 303]
    assert session.files == []
    assert any("fd 302 close error" in note for note in exc_info.value.__notes__)


def test_shared_read_group_close_retains_fds_until_owner_close_succeeds(monkeypatch):
    closed = []
    monkeypatch.setattr(os, "close", lambda fd: closed.append(fd))

    executor = object()
    owner_close = Mock(side_effect=RuntimeError("owner_close stream sync failed"))
    group = _stub_group(
        executor=executor,
        owner_close=owner_close,
        files={("a", 1): 401, ("b", 2): 402, ("c", 3): 403},
    )

    # While owner_close fails, both executor and its CUfile-registered fds stay retained.
    with pytest.raises(RuntimeError, match="owner_close stream sync failed"):
        group.close()

    assert closed == []
    assert group.executor is executor
    assert group.files == {("a", 1): 401, ("b", 2): 402, ("c", 3): 403}

    # Once owner_close succeeds on retry, executor clears and every fd closes once.
    owner_close.side_effect = None
    group.close()
    assert group.executor is None
    assert group.files == {}
    assert closed == [401, 402, 403]
    assert owner_close.call_count == 2

    # Subsequent retry must never double-close any fd.
    group.close()
    assert closed == [401, 402, 403]
    assert owner_close.call_count == 2


def test_shared_read_group_close_continues_across_fd_errors_and_no_double_close(
    monkeypatch,
):
    closed = []

    def flaky_close(fd):
        closed.append(fd)
        if fd == 501:
            raise OSError(errno.EIO, "fd 501 error")
        if fd == 502:
            raise OSError(errno.EIO, "fd 502 error")

    monkeypatch.setattr(os, "close", flaky_close)
    executor = object()
    owner_close = Mock()
    group = _stub_group(
        executor=executor,
        owner_close=owner_close,
        files={("a", 1): 501, ("b", 2): 502, ("c", 3): 503},
    )

    with pytest.raises(OSError, match="fd 501 error") as exc_info:
        group.close()

    assert owner_close.call_count == 1
    assert group.executor is None
    assert closed == [501, 502, 503]
    assert group.files == {}
    assert any("fd 502 error" in note for note in exc_info.value.__notes__)

    group.close()
    assert closed == [501, 502, 503]


def test_shared_read_group_close_respects_unsafe_flag(monkeypatch):
    closed = []
    monkeypatch.setattr(os, "close", lambda fd: closed.append(fd))
    owner_close = Mock()
    executor = object()
    group = _stub_group(
        executor=executor,
        owner_close=owner_close,
        files={("a", 1): 601},
        unsafe=True,
    )

    group.close()
    assert owner_close.call_count == 0
    assert closed == []
    assert group.executor is executor
    assert group.files == {("a", 1): 601}


@pytest.mark.skipif(os.name != "posix", reason="POSIX O_NONBLOCK and FIFO semantics")
def test_manifest_opens_nonblocking_and_rejects_fifo_and_non_regular_files(
    tmp_path, monkeypatch
):
    fifo = tmp_path / "weights.safetensors"
    os.mkfifo(fifo)
    session = _stub_session()

    # Opening a FIFO must fail closed immediately without blocking and without leaking an fd.
    with pytest.raises((OSError, ValueError)):
        session.manifest(fifo)
    assert session.files == []

    # Even if a filesystem allows opening a non-regular path, manifest must pass O_NONBLOCK,
    # reject non-regular st_mode, and close the fd immediately.
    open_flags = []
    closed = []
    monkeypatch.setattr(os, "open", lambda path, flags: open_flags.append(flags) or 777)
    monkeypatch.setattr(
        os,
        "fstat",
        lambda fd: SimpleNamespace(
            st_mode=stat.S_IFIFO | 0o600,
            st_size=4096,
            st_dev=1,
            st_ino=1,
            st_mtime_ns=0,
            st_ctime_ns=0,
        ),
    )
    monkeypatch.setattr(os, "close", lambda fd: closed.append(fd))

    with pytest.raises(ValueError, match="regular file"):
        session.manifest(fifo)

    assert len(open_flags) == 1
    assert open_flags[0] & os.O_NONBLOCK
    assert open_flags[0] & os.O_CLOEXEC
    assert open_flags[0] & os.O_DIRECT
    assert closed == [777]
    assert session.files == []


@pytest.mark.skipif(os.name != "posix", reason="POSIX fd lifecycle check")
def test_manifest_closes_fd_on_invalid_header(tmp_path, monkeypatch):
    import fcntl

    bad_file = tmp_path / "bad.safetensors"
    bad_file.write_bytes((1 << 30).to_bytes(8, "little") + b"\x00" * 8)

    real_open = os.open
    real_close = os.close
    opened = []
    closed = []

    def open_without_direct(path, flags):
        # Drop O_DIRECT so the test runs on tmpfs while preserving O_NONBLOCK/O_CLOEXEC.
        fd = real_open(path, flags & ~getattr(os, "O_DIRECT", 0))
        opened.append((fd, flags))
        return fd

    def tracked_close(fd):
        closed.append(fd)
        return real_close(fd)

    monkeypatch.setattr(os, "open", open_without_direct)
    monkeypatch.setattr(os, "close", tracked_close)

    session = _stub_session()
    session.native = SimpleNamespace(
        direct_bytes=Mock(return_value=(1 << 30).to_bytes(8, "little"))
    )

    with pytest.raises(ValueError, match="invalid safetensors header length"):
        session.manifest(bad_file)

    assert len(opened) == 1
    assert opened[0][1] & os.O_NONBLOCK
    assert closed == [opened[0][0]]
    assert session.files == []
    assert session.file_identities == {}
    with pytest.raises(OSError):
        fcntl.fcntl(opened[0][0], fcntl.F_GETFL)


@pytest.mark.skipif(os.name != "posix", reason="POSIX O_NONBLOCK semantics")
def test_manifest_and_shared_plan_clear_nonblock_after_regular_file_check(
    tmp_path, monkeypatch
):
    import fcntl
    import json

    import torch

    payload = b"\x00\x01\x02\x03"
    header = json.dumps(
        {"w": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]}}
    ).encode()
    ckpt = tmp_path / "valid.safetensors"
    raw = len(header).to_bytes(8, "little") + header + payload
    ckpt.write_bytes(raw)

    real_open = os.open
    open_flags = []

    def open_without_direct(path, flags):
        open_flags.append(flags)
        return real_open(path, flags & ~getattr(os, "O_DIRECT", 0))

    monkeypatch.setattr(os, "open", open_without_direct)

    session = _stub_session()
    session.native = SimpleNamespace(
        direct_bytes=lambda _reader, fd, off, n: os.pread(fd, n, off)
    )
    try:
        entries = session.manifest(ckpt)
        assert len(entries) == 1
        assert len(session.files) == 1
        assert open_flags[-1] & os.O_NONBLOCK
        registered_fd = session.files[0]
        assert not (fcntl.fcntl(registered_fd, fcntl.F_GETFL) & os.O_NONBLOCK)
    finally:
        session._close()

    # SharedReadGroup._plan() also opens with O_NONBLOCK and clears it on the registered fd.
    group = _stub_group()
    group.native = SimpleNamespace(
        owner_close=Mock(),
        owner_import=Mock(),
        owner_execute=Mock(),
    )
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda _dev: SimpleNamespace(cuda_stream=0)
    )
    fd_probe = real_open(ckpt, os.O_RDONLY)
    try:
        identity = SharedReadGroup._identity(fd_probe)
    finally:
        os.close(fd_probe)

    members = [
        {
            "sources": [identity],
            "allocations": [],
            "records": b"",
        }
    ]
    try:
        group._plan(members)
        assert open_flags[-1] & os.O_NONBLOCK
        assert identity in group.files
        plan_fd = group.files[identity]
        assert not (fcntl.fcntl(plan_fd, fcntl.F_GETFL) & os.O_NONBLOCK)
    finally:
        group.close()


@pytest.mark.skipif(os.name != "posix", reason="POSIX O_NONBLOCK semantics")
def test_shared_read_group_plan_opens_nonblocking_and_rejects_non_regular_file(
    monkeypatch,
):
    open_flags = []
    closed = []
    monkeypatch.setattr(os, "open", lambda path, flags: open_flags.append(flags) or 999)
    monkeypatch.setattr(
        os,
        "fstat",
        lambda fd: SimpleNamespace(
            st_mode=stat.S_IFIFO | 0o600,
            st_size=4096,
            st_dev=1,
            st_ino=1,
            st_mtime_ns=0,
            st_ctime_ns=0,
        ),
    )
    monkeypatch.setattr(os, "close", lambda fd: closed.append(fd))

    group = _stub_group()
    members = [
        {
            "sources": [("/fake/fifo.safetensors", 1, 2, 4096, 0, 0)],
            "allocations": [],
            "records": b"",
        }
    ]

    with pytest.raises(ValueError, match="regular file"):
        group._plan(members)

    assert len(open_flags) == 1
    assert open_flags[0] & os.O_NONBLOCK
    assert open_flags[0] & os.O_CLOEXEC
    assert open_flags[0] & os.O_DIRECT
    assert closed == [999]
    assert group.files == {}
