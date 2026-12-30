"""Return a long-lived Judge container to its image state between evaluations.

SForge created a fresh Judge container for every submission.  A Harbor sidecar
lives for the whole trial, so around each evaluation this module removes what
a candidate could have left behind:

* every descendant of the Judge process is killed, whatever account it runs
  as (the Judge is a child subreaper, so daemonized processes stay
  descendants);
* every process that does not run as root is killed (candidate code always
  runs as an unprivileged account; the Judge itself runs as root).  This is
  done per account with one ``kill(-1)``, which a fork bomb cannot outrun;
* every location an unprivileged account can write, plus the paths the task
  lists in ``judge.reset_paths``, is restored from a snapshot taken when the
  sidecar started, before any candidate code ran.

If a process survives, :func:`stop_candidate_processes` reports it and the
caller must not trust the container any more.

Kernel objects that outlive processes (System V IPC) are not covered.
"""

from __future__ import annotations

import ctypes
import os
import pwd
import signal
import stat
import subprocess
import time
import warnings
from typing import Dict, Iterable, List, NamedTuple, Sequence, Set

SKIP_TOP_LEVEL = ("/proc", "/sys", "/dev")
VOLATILE_DIRS = ("/dev/shm", "/dev/mqueue", "/tmp", "/var/tmp")
JUDGE_IMAGE_MARKER = "/opt/infrathon"
PR_SET_CHILD_SUBREAPER = 36
# Real uid of the short-lived helper that signals a candidate account.  It must
# differ from every candidate uid so the processes being killed cannot signal
# the helper first.
HELPER_UID = 2_000_000_001


def _candidate_gids() -> Set[int]:
    return {entry.pw_gid for entry in pwd.getpwall() if entry.pw_uid != 0 and entry.pw_gid != 0}


def _is_candidate_writable(info: os.stat_result, gids: Set[int]) -> bool:
    mode = info.st_mode
    if info.st_uid != 0:
        return True
    if mode & stat.S_IWOTH:
        return True
    return bool(mode & stat.S_IWGRP) and info.st_gid in gids


def discover_writable_roots(skip: Sequence[str] = ()) -> List[str]:
    """Top-most paths on the root filesystem an unprivileged user may alter."""
    gids = _candidate_gids()
    root_dev = os.lstat("/").st_dev
    skipped = {os.path.normpath(path) for path in (*SKIP_TOP_LEVEL, *skip)}
    found: List[str] = []
    stack = ["/"]
    while stack:
        current = stack.pop()
        try:
            entries = list(os.scandir(current))
        except OSError:
            continue
        for entry in entries:
            path = entry.path
            if path in skipped:
                continue
            try:
                info = entry.stat(follow_symlinks=False)
            except OSError:
                continue
            if stat.S_ISLNK(info.st_mode):
                continue
            if info.st_dev != root_dev:
                continue  # another mount: volumes, model mounts, /proc, ...
            if _is_candidate_writable(info, gids):
                found.append(path)
                continue
            if stat.S_ISDIR(info.st_mode):
                stack.append(path)
    return sorted(found)


def _dedupe(paths: Iterable[str]) -> List[str]:
    result: List[str] = []
    for path in sorted({os.path.normpath(p) for p in paths}):
        if any(path == kept or path.startswith(kept.rstrip("/") + "/") for kept in result):
            continue
        result.append(path)
    return result


class Process(NamedTuple):
    pid: int
    parent: int
    zombie: bool
    uids: Sequence[int]  # real, effective, saved, filesystem


def _acts_in_judge() -> bool:
    """Only ever act as root inside a Judge image (marked by ``/opt/infrathon``),
    so importing or testing this module on a workstation cannot kill anything."""
    return (os.geteuid() == 0 and os.path.isdir(JUDGE_IMAGE_MARKER)
            and os.path.isfile("/.dockerenv")
            and os.readlink("/proc/self/ns/pid") != "pid:[4026531836]")


def become_subreaper() -> bool:
    """Make orphaned descendants re-parent to this process instead of PID 1."""
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        return libc.prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) == 0
    except (OSError, AttributeError):
        return False


def process_table() -> Dict[int, Process]:
    table: Dict[int, Process] = {}
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        try:
            with open(f"/proc/{name}/status", encoding="utf-8", errors="replace") as stream:
                fields = dict(line.split(":", 1) for line in stream if ":" in line)
            table[int(name)] = Process(
                pid=int(name),
                parent=int(fields.get("PPid", "0").strip() or 0),
                zombie=fields.get("State", "").strip().startswith("Z"),
                uids=tuple(int(uid) for uid in fields.get("Uid", "").split()),
            )
        except (OSError, ValueError):
            continue
    return table


def _descendants(table: Dict[int, Process], root: int) -> List[int]:
    children: Dict[int, List[int]] = {}
    for process in table.values():
        children.setdefault(process.parent, []).append(process.pid)
    found: List[int] = []
    stack = [root]
    while stack:
        for child in children.get(stack.pop(), ()):
            found.append(child)
            stack.append(child)
    return found


def _unprivileged(table: Dict[int, Process]) -> List[Process]:
    own = os.getpid()
    return [
        process for process in table.values()
        if process.pid not in (own, 1) and not process.zombie
        and process.uids and any(uid != 0 for uid in process.uids)
    ]


def _signal_account(uid: int) -> None:
    """SIGKILL every process of ``uid`` with a single ``kill(-1)``.

    The kernel delivers it to all of them under the lock ``fork`` needs, and a
    process with a fatal signal pending cannot fork, so nothing escapes by
    forking faster than ``/proc`` can be scanned.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)  # fork in a threaded process
        child = os.fork()
    if child == 0:
        try:
            try:
                os.setresuid(HELPER_UID, uid, HELPER_UID)
            except OSError:  # uid not mapped in this user namespace
                os.setresuid(uid, uid, uid)
            os.kill(-1, signal.SIGKILL)
        except BaseException:
            pass
        finally:
            os._exit(0)
    try:
        os.waitpid(child, 0)
    except ChildProcessError:
        pass


def _reap() -> None:
    """Collect killed processes that were re-parented to this process."""
    while True:
        try:
            pid, _ = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            return
        if pid == 0:
            return


def stop_candidate_processes(grace_seconds: float = 10.0) -> List[int]:
    """Kill everything an evaluation may have left running.

    Kills every descendant of the calling process and every process that does
    not run as root.  Returns the pids that are still alive after
    ``grace_seconds``; an empty list means the container is quiet.  The caller
    must have no other child process running.
    """
    if not _acts_in_judge():
        raise RuntimeError("refusing cleanup outside a private Judge container")
    own = os.getpid()
    deadline = time.monotonic() + grace_seconds
    while True:
        table = process_table()
        targets = {pid for pid in _descendants(table, own) if not table[pid].zombie}
        unprivileged = _unprivileged(table)
        targets.update(process.pid for process in unprivileged)
        targets.discard(own)
        if not targets:
            _reap()
            return []
        if time.monotonic() >= deadline:
            return sorted(targets)
        accounts = {process.uids[0] for process in unprivileged if process.uids[0] != 0}
        for uid in sorted(accounts):
            _signal_account(uid)
        for pid in targets:
            try:
                os.kill(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
        _reap()
        time.sleep(0.05)


def _clear_children(path: str) -> None:
    """Delete everything inside ``path``; raise if something cannot be deleted.

    ``rm`` walks the tree without recursion limits or path-length limits, which
    a candidate could otherwise use to make the reset fail.
    """
    try:
        names = os.listdir(path)
    except OSError:
        return
    for start in range(0, len(names), 200):
        batch = [os.path.join(path, name) for name in names[start:start + 200]]
        subprocess.run(["rm", "-rf", "--one-file-system", "--", *batch],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    left = [name for name in os.listdir(path) if not os.path.ismount(os.path.join(path, name))]
    if left:
        raise RuntimeError(f"could not clear {path}: {len(left)} entries remain")


def _require_private_scratch(mounts: Iterable[str]) -> None:
    """Never expand cleanup to an ordinary directory, submount or data volume."""
    selected = []
    for line in mounts:
        head, separator, tail = line.partition(" - ")
        fields = head.split()
        if len(fields) < 6 or not separator:
            raise RuntimeError("cannot check private Judge scratch mounts")
        if fields[4].startswith("/scratch/"):
            raise RuntimeError("refusing a nested mount under /scratch")
        if fields[4] == "/scratch":
            flags = fields[5].split(",")
            selected.append(fields[3] == "/" and {"rw", "nosuid", "nodev"}.issubset(flags)
                            and tail.split()[:2] == ["tmpfs", "tmpfs"])
    if selected != [True]:
        raise RuntimeError("expected a private /scratch tmpfs in this Judge")


def _release_miles_scratch() -> None:
    if os.environ.get("INFRATHON_MILES_SCRATCH") != "1":
        return
    if not _acts_in_judge():
        raise RuntimeError("refusing scratch cleanup outside a private Judge")
    with open("/proc/self/mountinfo", encoding="utf-8", errors="surrogateescape") as mounts:
        _require_private_scratch(mounts)
    _clear_children("/scratch")
    if os.listdir("/scratch"):
        raise RuntimeError("Judge /scratch is not empty after cleanup")


class Pristine:
    """Snapshot of the candidate-writable part of the image."""

    def __init__(
        self,
        store_dir: str,
        *,
        explicit_paths: Sequence[str],
        scan: bool,
        max_bytes: int,
        protected: Sequence[str] = (),
    ) -> None:
        self.store_dir = store_dir
        self.explicit_paths = tuple(explicit_paths)
        self.scan = scan
        self.max_bytes = max_bytes
        self.protected = tuple(protected)
        self.roots: List[str] = []
        self.archive = os.path.join(store_dir, "pristine.tar")

    def capture(self) -> List[str]:
        os.makedirs(self.store_dir, mode=0o700, exist_ok=True)
        roots = [path for path in self.explicit_paths if os.path.lexists(path)]
        if self.scan:
            roots.extend(discover_writable_roots(skip=self.protected))
        self.roots = [
            path for path in _dedupe(roots)
            if not any(path == p or path.startswith(p.rstrip("/") + "/") for p in self.protected)
        ]
        members = [path.lstrip("/") for path in self.roots]
        command = ["tar", "--numeric-owner", "-cpf", self.archive, "-C", "/", "--"] + members
        if not members:
            command = ["tar", "-cf", self.archive, "--files-from", "/dev/null"]
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if result.returncode not in (0, 1):  # 1: a file changed or was a socket
            raise RuntimeError(
                "pristine snapshot failed: " + result.stdout.decode("utf-8", "replace")[-2000:]
            )
        os.chmod(self.archive, 0o600)
        size = os.path.getsize(self.archive)
        if size > self.max_bytes:
            raise RuntimeError(
                f"pristine snapshot is {size} bytes (limit {self.max_bytes}); "
                "narrow judge.reset_paths or raise judge.reset_max_bytes"
            )
        return list(self.roots)

    def clear_scratch(self) -> None:
        """Free the round's tmpfs memory before the other side resumes."""
        if not _acts_in_judge():
            raise RuntimeError("refusing scratch cleanup outside a private Judge container")
        _release_miles_scratch()
        for path in VOLATILE_DIRS:
            if os.path.isdir(path) and not os.path.islink(path):
                _clear_children(path)

    def restore(self) -> None:
        self.clear_scratch()
        for path in self.roots:
            try:
                info = os.lstat(path)
            except FileNotFoundError:
                continue
            if stat.S_ISDIR(info.st_mode):
                _clear_children(path)
            else:
                try:
                    os.unlink(path)
                except OSError:
                    pass
        if not self.roots:
            return
        result = subprocess.run(
            ["tar", "--numeric-owner", "--same-owner", "-xpf", self.archive, "-C", "/"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        if result.returncode != 0:
            raise RuntimeError(
                "pristine restore failed: " + result.stdout.decode("utf-8", "replace")[-2000:]
            )
