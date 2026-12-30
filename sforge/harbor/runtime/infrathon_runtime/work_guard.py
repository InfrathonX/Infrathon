"""Work PID 1. Preserve the submission's foreground pipeline across rounds.

The local submitter socket identifies a foreground chain using SO_PEERCRED.
Only root in the Judge (or Harbor's root collect hook) can open the separate
control socket. A held connection is a lease: EOF without a release shuts
Work down, never restarts it concurrently with an unaccounted evaluation.
This file is installed standalone in the Work image.
"""

from __future__ import annotations

import json
import os
import pwd
import re
import select
import signal
import socket
import stat
import struct
import subprocess
import sys
import time
from collections import OrderedDict
from functools import cache
from typing import NamedTuple

INBOX = "/infrathon/inbox"
PRIVATE = INBOX + "/.work-guard"
CONTROL = PRIVATE + "/control.sock"
READY = "/infrathon/outbox/ready"
REGISTER = "/run/infrathon/submit.sock"
SETTLE_SECONDS = 10.0


class Process(NamedTuple):
    pid: int
    start: int
    parent: int
    state: bytes

    @property
    def identity(self):
        return self.pid, self.start


def _verify_task(expected, config="/opt/infrathon/client.json"):
    """Refuse a mixed Work/Judge deployment before the agent clock starts."""
    with open(config, encoding="utf-8") as stream:
        task_id = json.load(stream)["task_id"]
    with open(READY, encoding="utf-8") as stream:
        judge_id = json.load(stream)["task_id"]
    if not task_id or task_id != judge_id or (expected and task_id != expected):
        raise RuntimeError("Inconsistent Work, Judge or Compose task ID. Rebuild the task images.")


def _require_work_pid1():
    if (os.getpid() != 1 or os.geteuid() != 0 or not os.path.isfile("/.dockerenv")
            or os.readlink("/proc/self/ns/pid") == "pid:[4026531836]"
            or not os.path.isfile("/opt/infrathon/work_guard.py")):
        raise RuntimeError("Work guard requires PID 1 in a private Work container")


def _process(pid: int) -> Process | None:
    """Exclude PID 1, trusted root control commands and dead processes."""
    if pid <= 1:
        return None
    try:
        with open(f"/proc/{pid}/status", "rb") as stream:
            uids = next(line.split()[1:] for line in stream if line.startswith(b"Uid:"))
        with open(f"/proc/{pid}/stat", "rb") as stream:
            fields = stream.read().rsplit(b") ", 1)[1].split()
        # Docker exec health checks and the collect hook run as root.
        # A daemon orphaned by such a command belongs to PID 1 and must go.
        if all(uid == b"0" for uid in uids) and fields[1] != b"1":
            return None
    except (FileNotFoundError, ProcessLookupError):
        return None
    if fields[0] in (b"Z", b"X"):
        return None
    state = fields[0]
    if state == b"T" and int(fields[17]) > 1:
        # A group stop can still be in progress after the leader has stopped.
        for tid in os.listdir(f"/proc/{pid}/task"):
            try:
                with open(f"/proc/{pid}/task/{tid}/stat", "rb") as stream:
                    thread_state = stream.read().rsplit(b") ", 1)[1].split()[0]
            except (FileNotFoundError, ProcessLookupError):
                continue
            if thread_state not in (b"T", b"Z", b"X"):
                state = thread_state
                break
    return Process(pid, int(fields[19]), int(fields[1]), state)


def _workload():
    return [p for name in os.listdir("/proc") if name.isdecimal()
            if (p := _process(int(name))) is not None]


def _ancestors(pid: int):
    chain = set()
    while (p := _process(pid)) is not None and p.identity not in chain:
        chain.add(p.identity)
        pid = p.parent
    return chain


def _log_readers(chain: set, uid: int):
    """Harbor runs both Codex and Claude as ``agent ... | tee /logs/agent/...``.

    The log reader is a sibling. Killing it would break the agent's stdout
    on return. Match the executable and actual pipe, never just a job name.
    """
    def pipe(pid, fd):
        try:
            name = os.readlink(f"/proc/{pid}/fd/{fd}")
        except OSError:
            return None
        return name if name.startswith("pipe:[") else None

    readers = set()
    parents = {pid for pid, _ in chain}
    siblings = [p for p in _workload() if p.parent in parents and p.identity not in chain]
    # Reading another user's /proc/*/fd as Docker root would require
    # CAP_SYS_PTRACE. PID 1 is single threaded. Inspect as the agent instead.
    gid = os.getegid()
    os.setegid(pwd.getpwuid(uid).pw_gid)
    try:
        os.seteuid(uid)
        outputs = {link for pid in parents for fd in (1, 2) if (link := pipe(pid, fd))}
        for p in siblings:
            try:
                if (pipe(p.pid, 0) in outputs
                        and os.path.samefile(f"/proc/{p.pid}/exe", "/usr/bin/tee")):
                    readers.add(p.identity)
            except OSError:
                continue
    finally:
        os.seteuid(0)
        os.setegid(gid)
    return readers


@cache
def _pidfd_functions():
    if hasattr(os, "pidfd_open") and hasattr(signal, "pidfd_send_signal"):
        return os.pidfd_open, signal.pidfd_send_signal

    # The PyTorch image's Conda Python was compiled without these bindings.
    import ctypes

    def checked(result, _func, _args):
        if result < 0:
            err = ctypes.get_errno()
            raise OSError(err, os.strerror(err))
        return result

    lib = ctypes.CDLL("/opt/infrathon/pidfd.so", use_errno=True)
    lib.work_pidfd_open.errcheck = lib.work_pidfd_signal.errcheck = checked
    return lib.work_pidfd_open, lib.work_pidfd_signal


def _signal(p: Process, sig: int):
    # Never signal by PID alone: a short-lived compiler may have exited and
    # its PID may since have been reassigned to a different process.
    _require_work_pid1()
    try:
        open_pid, send = _pidfd_functions()
        fd = open_pid(p.pid)
        try:
            current = _process(p.pid)
            if current and current.identity == p.identity:
                send(fd, sig)
        finally:
            os.close(fd)
    except ProcessLookupError:
        pass


def _reap():
    try:
        while os.waitpid(-1, os.WNOHANG)[0]:
            pass
    except ChildProcessError:
        pass


def _quiet(keep: set, stopped: set) -> int:
    """Terminate background jobs, stop the foreground, then verify both."""
    killed = set()
    deadline = time.monotonic() + SETTLE_SECONDS
    quiet = False
    while time.monotonic() < deadline:
        _reap()
        pending = False
        processes = _workload()
        running = {p.pid for p in processes if p.identity in keep and p.state != b"T"}
        for p in processes:
            if p.identity not in keep:
                _signal(p, signal.SIGKILL)
                killed.add(p.identity)
            elif p.state != b"T":
                # Stop parents first. Otherwise a job-control shell can see
                # a child stop and report 128 + SIGSTOP as its exit status.
                if p.parent not in running:
                    _signal(p, signal.SIGSTOP)
                    stopped.add(p.identity)
            else:
                continue
            pending = True
        if not pending and quiet:
            return len(killed)
        quiet = not pending
        time.sleep(0.025)
    raise RuntimeError("Work did not become idle")


def _resume(stopped: set):
    # Reverse the order: a shell must wake up to running children.
    deadline = time.monotonic() + SETTLE_SECONDS
    while True:
        waiting = [p for p in _workload() if p.identity in stopped and p.state == b"T"]
        if not waiting:
            return
        if time.monotonic() > deadline:
            raise RuntimeError("Work could not resume")
        parents = {p.parent for p in waiting}
        for p in waiting:
            if p.pid not in parents:
                _signal(p, signal.SIGCONT)
        time.sleep(0.005)


def _listen(path: str, mode: int):
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    listener.bind(path)
    os.chmod(path, mode)
    listener.listen(16)
    return listener


class WorkGuard:
    def __init__(self):
        self.agent = pwd.getpwnam("agent").pw_uid
        self.chains = OrderedDict()
        self.lease = None
        self.deadline = 0.0
        self.sealed = False
        self.stopped = set()
        self.keep = set()
        self.violation = False

    def _seal(self):
        """Prove quiescence to the Judge even after Docker stops this service."""
        self.keep.clear()
        _quiet(set(), self.stopped)
        # Never acknowledge a failed cleanup, including on a later hold.
        self.sealed = True
        with open(READY, "rb") as stream:
            ready = json.load(stream)
        token = ready.get("seal_id") if isinstance(ready, dict) else None
        if not isinstance(token, str) or not re.fullmatch("[0-9a-f]{32}", token):
            raise ValueError("missing or invalid Judge seal ID")
        temporary = os.path.join(PRIVATE, "sealed.tmp")
        with open(temporary, "w", encoding="ascii") as stream:
            stream.write(token)
        os.replace(temporary, os.path.join(PRIVATE, "sealed"))

    def _handle(self, conn: socket.socket, local: bool):
        conn.settimeout(1.0)
        pid, uid, _ = struct.unpack("3i", conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
        request = conn.recv(128).decode("ascii")
        if local:
            if uid != self.agent or pid <= 1 or not re.fullmatch("[0-9a-f]{32}", request):
                raise ValueError("invalid submitter")
            if self.lease or self.sealed:
                raise ValueError("Work is busy or closed")
            if len(self.chains) >= 64:
                self.chains.popitem(last=False)
            chain = _ancestors(pid)
            self.chains[request] = chain | _log_readers(chain, uid)
            conn.sendall(b"registered")
            return
        if uid != 0:
            raise ValueError("untrusted control request")
        if request == "seal":
            # Harbor's deadline. No writes to the submitted files during
            # collection, even if a review is running or no one submitted.
            self._seal()
            conn.sendall(b"sealed")
            return
        if self.lease:
            raise ValueError("Work already held")
        command, submission, seconds = request.split()
        if command not in ("hold", "backup") or not seconds.isdecimal():
            raise ValueError("bad handoff")
        if self.sealed:
            conn.sendall(b"sealed")
            return
        self.keep = self.chains.pop(submission, set())
        if not self.keep or not any(p.identity in self.keep for p in _workload()):
            raise ValueError("no live submitter or agent")
        self.stopped.clear()
        self.violation = False
        try:
            count = _quiet(self.keep, self.stopped)
            if command == "backup":
                # Docker pause blocks the ordinary root collect hook. Capture
                # the actual files *now*, not the archive sent before review.
                subprocess.run([sys.executable, "-I", "/usr/local/bin/sforge-submit",
                                "--paused-snapshot"], check=True, timeout=120)
            conn.sendall(f"held {count}".encode())
        except Exception:
            _resume(self.stopped)
            raise
        self.lease = conn
        self.deadline = time.monotonic() + int(seconds)
        print(f"Work held: {count} background process(es) removed", flush=True)

    def _check(self):
        if not self.lease:
            if self.sealed and _workload():
                _quiet(set(), self.stopped)
            return
        if time.monotonic() >= self.deadline:
            raise RuntimeError("Judge lease expired; stopping Work")
        if any(p.identity not in self.keep or p.state != b"T" for p in _workload()):
            self.violation = True
            _quiet(self.keep, self.stopped)

    def serve(self):
        _require_work_pid1()
        _verify_task(os.environ.get("INFRATHON_EXPECTED_TASK"))
        # Fail during startup if this kernel or image cannot signal by pidfd.
        open_pid, send = _pidfd_functions()
        fd = open_pid(1)
        try:
            send(fd, 0)
        finally:
            os.close(fd)
        info = os.lstat(INBOX)
        if info.st_uid != 0 or not stat.S_ISDIR(info.st_mode) or not info.st_mode & stat.S_ISVTX:
            raise RuntimeError("Work inbox must be a root-owned sticky directory")
        for directory in (PRIVATE, os.path.dirname(REGISTER)):
            os.makedirs(directory, exist_ok=True)
            info = os.lstat(directory)
            if not stat.S_ISDIR(info.st_mode) or info.st_uid != 0:
                raise RuntimeError("untrusted control directory")
        os.chmod(PRIVATE, 0o700)
        try:
            os.unlink(os.path.join(PRIVATE, "sealed"))
        except FileNotFoundError:
            pass
        os.chmod(os.path.dirname(REGISTER), 0o755)
        control = _listen(CONTROL, 0o600)
        register = _listen(REGISTER, 0o666)
        while True:
            _reap()
            readers = [control, register]
            if self.lease:
                readers.append(self.lease)
            ready, _, _ = select.select(readers, [], [], 0.25 if self.lease else 1.0)
            self._check()
            for reader in ready:
                if reader is self.lease:
                    if reader.recv(32) != b"release":
                        raise RuntimeError("Judge disconnected without cleanup; stopping Work")
                    if not self.sealed:
                        _resume(self.stopped)
                    reader.sendall(b"violation" if self.violation else b"released")
                    reader.close()
                    self.lease = None
                    continue
                conn, _ = reader.accept()
                try:
                    self._handle(conn, reader is register)
                except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                    if reader is control:
                        print(f"Work handoff failed: {exc}", file=sys.stderr, flush=True)
                finally:
                    if conn is not self.lease:
                        conn.close()


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    WorkGuard().serve()
