"""File exchange between containers that share a volume but not trust.

Every exchange directory has exactly one writer.  A reader opens what it finds
there without following links or blocking, accepts regular files only, bounds
the size, and can insist on the owner.
"""

from __future__ import annotations

import json
import os
import stat
import threading
from typing import Any, Dict, List, Optional


def atomic_write_json(path: str, payload: Any, mode: int) -> None:
    temporary = f"{path}.tmp-{os.getpid()}-{threading.get_ident()}"
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, mode)
    try:
        os.fchmod(fd, mode)
        with os.fdopen(fd, "w", encoding="utf-8", closefd=False) as stream:
            json.dump(payload, stream, indent=2, sort_keys=True)
            stream.write("\n")
    finally:
        os.close(fd)
    os.replace(temporary, path)


def atomic_write_bytes(path: str, payload: bytes, mode: int) -> None:
    temporary = f"{path}.tmp-{os.getpid()}-{threading.get_ident()}"
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, mode)
    try:
        os.fchmod(fd, mode)
        with os.fdopen(fd, "wb", closefd=False) as stream:
            stream.write(payload)
    finally:
        os.close(fd)
    os.replace(temporary, path)


def read_regular_file(path: str, max_bytes: int, owner_uid: Optional[int] = None,
                      what: str = "file") -> bytes:
    """Read an untrusted file; raise ``ValueError`` if it is not admissible."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError as exc:
        raise ValueError(f"{what} cannot be opened") from exc
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"{what} is not a regular file")
        if owner_uid is not None and info.st_uid != owner_uid:
            raise ValueError(f"{what} has an unexpected owner")
        if info.st_size > max_bytes:
            raise ValueError(f"{what} exceeds the size limit")
        chunks: List[bytes] = []
        remaining = max_bytes + 1
        while remaining > 0:
            chunk = os.read(fd, min(1024 * 1024, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        data = b"".join(chunks)
    finally:
        os.close(fd)
    if len(data) > max_bytes:
        raise ValueError(f"{what} exceeds the size limit")
    return data


def read_json_file(path: str, max_bytes: int = 4 * 1024 * 1024,
                   owner_uid: Optional[int] = None) -> Optional[Dict[str, Any]]:
    """A JSON object from an exchange directory, or None if absent or unusable."""
    try:
        data = json.loads(read_regular_file(path, max_bytes, owner_uid).decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return None
    return data if isinstance(data, dict) else None


def make_private_parent(*directories: str) -> None:
    """Make the parent of each exchange directory root-only.

    Code that runs unprivileged in this container must not even be able to
    open a file on a shared volume: an open file is enough for a lock-based
    signalling channel to the container on the other side.
    """
    for parent in {os.path.dirname(directory.rstrip("/")) for directory in directories}:
        if parent not in ("", "/"):
            os.chown(parent, 0, 0)
            os.chmod(parent, 0o700)
