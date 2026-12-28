"""Shared safe file and strict JSON I/O primitives."""

from __future__ import annotations

import contextlib
import errno
import json
import os
import secrets
import stat
import sys
from collections.abc import Iterator
from pathlib import Path, PurePosixPath
from typing import IO, Any

_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_O_NONBLOCK = getattr(os, "O_NONBLOCK", 0)
_O_DIRECTORY = getattr(os, "O_DIRECTORY", 0)
_OPEN_DIR_FD = os.open in os.supports_dir_fd
_UNLINK_DIR_FD = os.unlink in os.supports_dir_fd
_STAT_DIR_FD = os.stat in os.supports_dir_fd
_REPLACE_DIR_FD = os.replace in os.supports_dir_fd
_RENAME_DIR_FD = os.rename in os.supports_dir_fd
MAX_IO_BYTES = 128 * 1024 * 1024


@contextlib.contextmanager
def _open_parent_dir_nofollow(parent: Path, field: str) -> Iterator[int]:
    if parent.is_symlink():
        raise ValueError(f"{field}: symlink directory refused ({parent.name})")
    try:
        dir_fd = os.open(parent, os.O_RDONLY | _O_NOFOLLOW | _O_DIRECTORY)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ValueError(f"{field}: symlink directory refused ({parent.name})") from None
        if exc.errno == errno.ENOENT:
            raise FileNotFoundError(f"{field}: parent directory not found ({parent.name})") from None
        raise ValueError(f"{field}: cannot open parent directory ({parent.name}): {exc.strerror or exc}") from None
    try:
        if not stat.S_ISDIR(os.fstat(dir_fd).st_mode):
            raise ValueError(f"{field}: parent is not a directory ({parent.name})")
        yield dir_fd
    finally:
        os.close(dir_fd)


def _check_parent_dir_nofollow(parent: Path, field: str) -> None:
    with _open_parent_dir_nofollow(parent, field):
        pass


def _check_leaf_safe(safe: Path, dir_fd: int, field: str) -> None:
    try:
        st = os.stat(safe.name, dir_fd=dir_fd, follow_symlinks=False) if _STAT_DIR_FD else os.lstat(safe)
    except FileNotFoundError:
        return
    if stat.S_ISLNK(st.st_mode):
        raise ValueError(f"{field}: symlink refused ({safe.name})")
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"{field}: expected regular file ({safe.name})")


def _unlink_tmp(tmp: Path, tmp_name: str, dir_fd: int) -> None:
    if _UNLINK_DIR_FD:
        try:
            os.unlink(tmp_name, dir_fd=dir_fd)
        except FileNotFoundError:
            pass
    else:
        tmp.unlink(missing_ok=True)


def _replace_in_parent(tmp: Path, safe: Path, tmp_name: str, dir_fd: int) -> None:
    if _REPLACE_DIR_FD:
        os.replace(tmp_name, safe.name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
    elif _RENAME_DIR_FD:
        os.rename(tmp_name, safe.name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
    else:
        os.replace(tmp, safe)


def reject_nonfinite(token: str) -> Any:
    raise ValueError(f"non-finite JSON constant refused: {token!r}")


def guard_path(path: str | Path, field: str = "path", *, root: Path | None = None) -> Path:
    if isinstance(path, str) and not path:
        raise ValueError(f"{field}: invalid path")
    p = Path(path)
    raw = str(p)
    if not raw or "\x00" in raw or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in raw):
        raise ValueError(f"{field}: invalid path")
    if ".." in PurePosixPath(raw.replace("\\", "/")).parts or ".." in p.parts:
        raise ValueError(f"{field}: path traversal ('..') refused")
    if p.is_symlink():
        raise ValueError(f"{field}: symlink refused ({p.name})")
    anchor = Path(p.anchor) if p.anchor else None
    for anc in p.parents:
        if (anchor is not None and (anc == anchor or anc.parent == anchor)) or anc == Path("."):
            continue
        if sys.platform == "darwin" and anc in {Path("/var"), Path("/etc")}:
            continue
        if anc.is_symlink():
            raise ValueError(f"{field}: symlink ancestor refused ({anc.name})")
    if root is not None and not p.resolve(strict=False).is_relative_to(root.resolve(strict=False)):
        raise ValueError(f"{field}: path escapes root ({p.name})")
    return p


def read_bytes_safe(
    path: str | Path,
    *,
    field: str = "path",
    max_bytes: int = MAX_IO_BYTES,
    root: Path | None = None,
) -> bytes:
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes <= 0:
        raise ValueError(f"{field}: max_bytes must be a positive integer")
    safe = guard_path(path, field, root=root)
    with _open_parent_dir_nofollow(safe.parent, field) as dir_fd:
        try:
            if _OPEN_DIR_FD:
                fd = os.open(safe.name, os.O_RDONLY | _O_NOFOLLOW | _O_NONBLOCK, dir_fd=dir_fd)
            else:
                fd = os.open(safe, os.O_RDONLY | _O_NOFOLLOW | _O_NONBLOCK)
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise ValueError(f"{field}: symlink refused ({safe.name})") from None
            raise
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"{field}: expected regular file ({safe.name})")
        if st.st_size > max_bytes:
            raise ValueError(f"{field}: file exceeds {max_bytes} byte limit")
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            raw = fh.read(max_bytes + 1)
    finally:
        if fd >= 0:
            os.close(fd)
    if len(raw) > max_bytes:
        raise ValueError(f"{field}: file exceeds {max_bytes} byte limit")
    return raw


def read_text_safe(
    path: str | Path,
    *,
    encoding: str = "utf-8",
    errors: str = "strict",
    field: str = "path",
    max_bytes: int = MAX_IO_BYTES,
    root: Path | None = None,
) -> str:
    return read_bytes_safe(path, field=field, max_bytes=max_bytes, root=root).decode(encoding, errors)


def open_read_safe(
    path: str | Path,
    mode: str = "r",
    *,
    encoding: str | None = None,
    errors: str = "strict",
    newline: str | None = None,
    field: str = "path",
    root: Path | None = None,
) -> IO[Any]:
    if mode not in ("r", "rb"):
        raise ValueError(f"{field}: unsupported read mode {mode!r}")
    safe = guard_path(path, field, root=root)
    with _open_parent_dir_nofollow(safe.parent, field) as dir_fd:
        try:
            if _OPEN_DIR_FD:
                fd = os.open(safe.name, os.O_RDONLY | _O_NOFOLLOW | _O_NONBLOCK, dir_fd=dir_fd)
            else:
                fd = os.open(safe, os.O_RDONLY | _O_NOFOLLOW | _O_NONBLOCK)
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise ValueError(f"{field}: symlink refused ({safe.name})") from None
            raise
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"{field}: expected regular file ({safe.name})")
        if "b" in mode:
            handle = os.fdopen(fd, mode)
        else:
            handle = os.fdopen(fd, mode, encoding=encoding or "utf-8", errors=errors, newline=newline)
        fd = -1
        return handle
    finally:
        if fd >= 0:
            os.close(fd)


def write_bytes_atomic(
    path: str | Path,
    data: bytes | bytearray | memoryview,
    *,
    field: str = "path",
    root: Path | None = None,
    file_mode: int = 0o644,
) -> Path:
    safe = guard_path(path, field, root=root)
    safe.parent.mkdir(parents=True, exist_ok=True)
    tmp_name = f".{safe.name}.{os.getpid()}.{secrets.token_hex(6)}.tmp"
    tmp = safe.parent / tmp_name
    with _open_parent_dir_nofollow(safe.parent, field) as dir_fd:
        _check_leaf_safe(safe, dir_fd, field)
        fd = -1
        try:
            if _OPEN_DIR_FD:
                fd = os.open(tmp_name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_NOFOLLOW, file_mode, dir_fd=dir_fd)
            else:
                fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_NOFOLLOW, file_mode)
            with os.fdopen(fd, "wb") as fh:
                fd = -1
                fh.write(data)
                fh.flush()
                os.fchmod(fh.fileno(), file_mode)
                os.fsync(fh.fileno())
            _check_leaf_safe(safe, dir_fd, field)
            _replace_in_parent(tmp, safe, tmp_name, dir_fd)
            return safe
        except BaseException:
            if fd >= 0:
                os.close(fd)
            _unlink_tmp(tmp, tmp_name, dir_fd)
            raise


def write_text_atomic(
    path: str | Path,
    text: str,
    *,
    encoding: str = "utf-8",
    field: str = "path",
    root: Path | None = None,
    file_mode: int = 0o644,
) -> Path:
    return write_bytes_atomic(path, text.encode(encoding), field=field, root=root, file_mode=file_mode)


@contextlib.contextmanager
def open_write_atomic(
    path: str | Path,
    mode: str = "w",
    *,
    encoding: str | None = None,
    newline: str | None = None,
    field: str = "path",
    root: Path | None = None,
    file_mode: int = 0o644,
) -> Iterator[IO[Any]]:
    if mode not in ("w", "wb"):
        raise ValueError(f"{field}: unsupported write mode {mode!r}")
    safe = guard_path(path, field, root=root)
    safe.parent.mkdir(parents=True, exist_ok=True)
    tmp_name = f".{safe.name}.{os.getpid()}.{secrets.token_hex(6)}.tmp"
    tmp = safe.parent / tmp_name
    with _open_parent_dir_nofollow(safe.parent, field) as dir_fd:
        _check_leaf_safe(safe, dir_fd, field)
        fd = -1
        try:
            if _OPEN_DIR_FD:
                fd = os.open(tmp_name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_NOFOLLOW, file_mode, dir_fd=dir_fd)
            else:
                fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_NOFOLLOW, file_mode)
            if "b" in mode:
                fh = os.fdopen(fd, mode)
            else:
                fh = os.fdopen(fd, mode, encoding=encoding or "utf-8", newline=newline)
            fd = -1
            with fh:
                yield fh
                fh.flush()
                os.fchmod(fh.fileno(), file_mode)
                os.fsync(fh.fileno())
            _check_leaf_safe(safe, dir_fd, field)
            _replace_in_parent(tmp, safe, tmp_name, dir_fd)
        except BaseException:
            if fd >= 0:
                os.close(fd)
            _unlink_tmp(tmp, tmp_name, dir_fd)
            raise


@contextlib.contextmanager
def open_append_safe(
    path: str | Path,
    mode: str = "a",
    *,
    encoding: str | None = None,
    newline: str | None = None,
    field: str = "path",
    root: Path | None = None,
    file_mode: int = 0o644,
) -> Iterator[IO[Any]]:
    if mode not in ("a", "ab"):
        raise ValueError(f"{field}: unsupported append mode {mode!r}")
    safe = guard_path(path, field, root=root)
    safe.parent.mkdir(parents=True, exist_ok=True)
    with _open_parent_dir_nofollow(safe.parent, field) as dir_fd:
        _check_leaf_safe(safe, dir_fd, field)
        try:
            if _OPEN_DIR_FD:
                fd = os.open(safe.name, os.O_WRONLY | os.O_CREAT | os.O_APPEND | _O_NOFOLLOW, file_mode, dir_fd=dir_fd)
            else:
                fd = os.open(safe, os.O_WRONLY | os.O_CREAT | os.O_APPEND | _O_NOFOLLOW, file_mode)
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise ValueError(f"{field}: symlink refused ({safe.name})") from None
            raise
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise ValueError(f"{field}: expected regular file ({safe.name})")
            if "b" in mode:
                fh = os.fdopen(fd, mode)
            else:
                fh = os.fdopen(fd, mode, encoding=encoding or "utf-8", newline=newline)
            fd = -1
            with fh:
                yield fh
                fh.flush()
                os.fsync(fh.fileno())
        finally:
            if fd >= 0:
                os.close(fd)


def loads_strict(text: str | bytes | bytearray) -> Any:
    return json.loads(text, parse_constant=reject_nonfinite)


def dumps_strict(obj: Any, **kwargs: Any) -> str:
    if kwargs.pop("allow_nan", False) is True:
        raise ValueError("allow_nan=True is refused")
    return json.dumps(obj, allow_nan=False, **kwargs)


def load_json_safe(
    path: str | Path,
    *,
    field: str = "path",
    max_bytes: int = MAX_IO_BYTES,
    root: Path | None = None,
) -> Any:
    return loads_strict(read_text_safe(path, field=field, max_bytes=max_bytes, root=root))


read_json_safe = load_json_safe
