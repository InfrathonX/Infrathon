"""Mandatory Work process handoff, plus optional whole-container pause.

SForge paused the Work container from the host while the Judge measured on the
same card.  Compose has no equivalent, so this is opt-in: when the host's
Docker socket is mounted at ``/run/infrathon/docker.sock`` the sidecar pauses
the ``main`` service of its own Compose project for the duration of each
evaluation, using the Docker Engine API directly (no Docker CLI needed).

Candidate code runs as an unprivileged account and cannot open the socket;
:func:`socket_is_private` refuses to use a socket where that is not true.
"""

from __future__ import annotations

import grp
import http.client
import json
import os
import pwd
import socket
import stat
import struct
import urllib.parse
from typing import Any, Optional, Tuple

SOCKET_PATH = "/run/infrathon/docker.sock"


class WorkLease:
    """The Judge keeps this channel open until cleanup has been verified."""

    def __init__(self, inbox: str):
        self.directory = os.path.join(inbox, ".work-guard")
        self.conn = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        self.held = False

    def hold(self, submission: str, timeout: int, backup: bool) -> str:
        # The inbox itself is agent-writable. Never trust an agent-created
        # socket, symlink or directory, even if it speaks the right protocol.
        info = os.lstat(self.directory)
        if not stat.S_ISDIR(info.st_mode) or info.st_uid or info.st_mode & 0o077:
            raise RuntimeError("untrusted Work control directory")
        self.conn.settimeout(150 if backup else 15)
        self.conn.connect(os.path.join(self.directory, "control.sock"))
        _, uid, _ = struct.unpack("3i", self.conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
        if uid != 0:
            raise RuntimeError("untrusted Work controller")
        operation = "backup" if backup else "hold"
        self.conn.sendall(f"{operation} {submission} {timeout}".encode("ascii"))
        reply = self.conn.recv(64)
        if reply == b"sealed":
            return "sealed for final collection"
        if not reply.startswith(b"held ") or not reply[5:].isdigit():
            raise RuntimeError("Work did not confirm cleanup")
        self.held = True
        return f"held, {int(reply[5:])} background process(es) removed"

    def release(self) -> None:
        if self.held:
            self.conn.settimeout(15)
            self.conn.sendall(b"release")
            reply = self.conn.recv(64)
            if not reply:
                raise ConnectionError("Work stopped during evaluation")
            if reply != b"released":
                raise RuntimeError("Work isolation was interrupted")
            self.held = False

    def close(self) -> None:
        self.conn.close()


class _UnixConnection(http.client.HTTPConnection):
    def __init__(self, path: str, timeout: float = 60.0) -> None:
        super().__init__("localhost", timeout=timeout)
        self._unix_path = path

    def connect(self) -> None:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        sock.connect(self._unix_path)
        self.sock = sock


def _call(path: str, method: str, url: str) -> Tuple[int, Any]:
    connection = _UnixConnection(path)
    try:
        connection.request(method, url, headers={"Host": "docker"})
        response = connection.getresponse()
        body = response.read()
    finally:
        connection.close()
    try:
        parsed = json.loads(body) if body else None
    except ValueError:
        parsed = None
    return response.status, parsed


def socket_is_private(path: str = SOCKET_PATH) -> bool:
    """True when ``path`` is a socket no unprivileged local account can open."""
    try:
        info = os.stat(path)
    except OSError:
        return False
    if not stat.S_ISSOCK(info.st_mode) or info.st_mode & 0o007:
        return False
    for account in pwd.getpwall():
        if account.pw_uid == 0:
            continue
        if account.pw_uid == info.st_uid or account.pw_gid == info.st_gid:
            return False
    for group in grp.getgrall():
        if group.gr_gid == info.st_gid and any(
            member != "root" for member in group.gr_mem
        ):
            return False
    return True


class WorkPauser:
    def __init__(self, socket_path: str, container_id: str) -> None:
        self.socket_path = socket_path
        self.container_id = container_id

    @classmethod
    def detect(cls, socket_path: str = SOCKET_PATH) -> Optional["WorkPauser"]:
        if not socket_is_private(socket_path):
            return None
        status, own = _call(socket_path, "GET", f"/containers/{socket.gethostname()}/json")
        if status != 200 or not isinstance(own, dict):
            return None
        labels = (own.get("Config") or {}).get("Labels") or {}
        project = labels.get("com.docker.compose.project")
        if not project:
            return None
        filters = json.dumps({"label": [
            f"com.docker.compose.project={project}",
            "com.docker.compose.service=main",
        ]})
        status, found = _call(
            socket_path, "GET", "/containers/json?all=1&filters=" + urllib.parse.quote(filters)
        )
        if status != 200 or not isinstance(found, list) or len(found) != 1:
            return None
        return cls(socket_path, found[0]["Id"])

    def state(self) -> Optional[str]:
        status, data = _call(self.socket_path, "GET", f"/containers/{self.container_id}/json")
        if status != 200 or not isinstance(data, dict):
            return None
        return (data.get("State") or {}).get("Status")

    def pause(self) -> bool:
        status, _ = _call(self.socket_path, "POST", f"/containers/{self.container_id}/pause")
        return status == 204 and self.state() == "paused"

    def unpause(self) -> bool:
        status, _ = _call(self.socket_path, "POST", f"/containers/{self.container_id}/unpause")
        return status == 204 and self.state() == "running"
