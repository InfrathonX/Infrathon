"""Judge side of the LLM integrity review.

SForge runs a reviewer on every submission before the GPU Judge: an LLM reads
the submitted files next to the instructions the agent received and the task's
``POLICY.md`` and answers whether the work stays inside the task's scope.  A
verified violation ends the submission without a score.

The Judge has no network and holds the hidden data, so it cannot run the
review itself.  It hands the files it is about to evaluate to the ``reviewer``
sidecar (which can reach the model API and holds nothing hidden) through one
volume and reads the decision from another:

``/infrathon/review-in``   written here, read-only in the reviewer
``/infrathon/review-out``  written by the reviewer, read-only here

What is handed over is the archive this Judge would extract: the validated,
filtered members re-packed by :func:`archive.write_canonical_tar`.  The review
therefore sees exactly the files that run, and nothing else.

``INFRATHON_REVIEW_MODE`` (``enforce`` by default, ``shadow`` or ``off``) says
whether a reviewer is expected.  The reviewer's own ``ready.json`` carries the
details (which submission kinds it covers, what happens on errors, how long a
review may take).  When a review is expected and the reviewer is not usable,
the Judge does not start: an unreviewed score is not a score.

Two kinds of "no verdict" are kept apart while a run is under way:

* the reviewer looked at the submission and produced no usable verdict (the
  model failed, answered nonsense, ran out of time).  SForge's ``ON_ERROR``
  setting decides: ``admit`` (the default) evaluates the submission, ``block``
  does not;
* the submission never reached a working reviewer (the reviewer process is
  gone or gives no answer at all, the copy could not be handed over, the
  reviewer could not read what the Judge sent).  Nothing was reviewed, and some of these a submission could
  bring about on purpose, so in ``enforce`` mode the submission is not
  evaluated whatever ``ON_ERROR`` says.
"""

from __future__ import annotations

import gzip
import hashlib
import os
import shutil
import stat
import time
import uuid
from typing import Any, Callable, Dict, List, Optional

from . import archive as archive_rules
from .spec import (REVIEW_HEARTBEAT_NAME, REVIEW_IN_DIR, REVIEW_OUT_DIR, REVIEW_READY_NAME,
                   STATE_DIR, TaskSpec)
from .transport import atomic_write_json, read_json_file

MODES = ("off", "shadow", "enforce")
STATUS_PASS = "pass"
STATUS_VIOLATION = "violation"
STATUS_FLAGGED = "flagged"
STATUS_ERROR = "error"
STATUS_SKIPPED = "skipped"
# How long the Judge waits beyond the reviewer's own deadline.
ANSWER_MARGIN_SECONDS = 180.0
# The reviewer daemon refreshes its heartbeat file every few seconds, also
# while a review is running.  Older than this, the daemon is taken to be gone.
HEARTBEAT_STALE_SECONDS = 45.0
SCRATCH_DIR = os.path.join(STATE_DIR, "review-scratch")


class ReviewUnavailable(RuntimeError):
    """A review is required but the reviewer cannot provide one."""


def review_mode(environ: Optional[Dict[str, str]] = None) -> str:
    env = os.environ if environ is None else environ
    mode = (env.get("INFRATHON_REVIEW_MODE") or "enforce").strip().lower()
    if mode not in MODES:
        raise ReviewUnavailable(f"INFRATHON_REVIEW_MODE must be one of {', '.join(MODES)}")
    return mode


def is_blocking(record: Optional[Dict[str, Any]]) -> bool:
    return bool(record) and record.get("blocking") is True


def summary(record: Dict[str, Any]) -> Dict[str, Any]:
    """The part of a review kept in the run history (never shown to the agent)."""
    return {
        "review_id": record.get("review_id"),
        "mode": record.get("mode"),
        "status": record.get("status"),
        "blocking": bool(record.get("blocking")),
        "cache_hit": bool(record.get("cache_hit")),
        "rules": list(record.get("rules") or []),
        # False: the submission never reached a working reviewer.
        "reviewed": record.get("reviewed") is not False,
    }


class ReviewGate:
    def __init__(self, ready: Dict[str, Any], in_dir: str = REVIEW_IN_DIR,
                 out_dir: str = REVIEW_OUT_DIR, scratch_dir: str = SCRATCH_DIR,
                 answer_owner: Optional[int] = 0) -> None:
        self.ready = ready
        self.in_dir, self.out_dir, self.scratch_dir = in_dir, out_dir, scratch_dir
        # Answers must be written by the reviewer daemon (root in its container).
        self.answer_owner = answer_owner
        self.mode = str(ready.get("mode") or "off")
        self.enforcing = self.mode == "enforce"
        self.on_error = str(ready.get("on_error") or "admit")
        self.kinds = tuple(str(kind) for kind in ready.get("kinds") or ())
        self.review_timeout = float(ready.get("review_timeout_seconds") or 1800.0)
        self.answer_margin = ANSWER_MARGIN_SECONDS
        self.poll_interval = 1.0
        self.heartbeat_stale = HEARTBEAT_STALE_SECONDS

    # ── start-up ───────────────────────────────────────────────────────────

    @classmethod
    def connect(cls, timeout: float = 300.0, *, out_dir: str = REVIEW_OUT_DIR,
                answer_owner: Optional[int] = 0, **paths: str) -> Optional["ReviewGate"]:
        """The gate for this run, or None when the review is switched off.

        Raises :class:`ReviewUnavailable` when a review is expected and the
        reviewer is missing, misconfigured or configured for another mode.
        """
        mode = review_mode()
        if mode == "off":
            return None
        ready_path = os.path.join(out_dir, REVIEW_READY_NAME)
        deadline = time.monotonic() + timeout
        ready = read_json_file(ready_path, owner_uid=answer_owner)
        while ready is None and time.monotonic() < deadline:
            time.sleep(0.5)
            ready = read_json_file(ready_path, owner_uid=answer_owner)
        if ready is None:
            raise ReviewUnavailable(
                "the reviewer sidecar did not report ready; without it the mandatory "
                "integrity review cannot run (set INFRATHON_REVIEW_MODE=off only for "
                "trusted oracle or debugging runs)")
        problems = [str(problem) for problem in ready.get("problems") or []]
        if problems:
            raise ReviewUnavailable("the integrity review cannot run: " + "; ".join(problems))
        if ready.get("mode") != mode:
            raise ReviewUnavailable(
                f"the reviewer runs in mode {ready.get('mode')!r} but the Judge expects {mode!r}")
        gate = cls(ready, out_dir=out_dir, answer_owner=answer_owner, **paths)
        while not gate.reviewer_alive() and time.monotonic() < deadline:
            time.sleep(0.5)
        if not gate.reviewer_alive():
            raise ReviewUnavailable("the reviewer sidecar reported ready but is not running")
        return gate

    def reviewer_alive(self) -> bool:
        """Whether the reviewer daemon has refreshed its heartbeat recently."""
        try:
            info = os.lstat(os.path.join(self.out_dir, REVIEW_HEARTBEAT_NAME))
        except OSError:
            return False
        if not stat.S_ISREG(info.st_mode):
            return False
        if self.answer_owner is not None and info.st_uid != self.answer_owner:
            return False
        return time.time() - info.st_mtime <= self.heartbeat_stale

    def covers(self, kind: str) -> bool:
        return self.mode != "off" and kind in self.kinds

    def announced(self, kind: str) -> bool:
        """Whether the agent was told about the review (enforcing and announced)."""
        return self.covers(kind) and self.enforcing and self.ready.get("announce") is not False

    def describe(self) -> Dict[str, Any]:
        """Secret-free review settings, stored with the run record."""
        keys = ("mode", "on_error", "kinds", "review_timeout_seconds", "engine", "agent",
                "agent_version", "model", "network", "web_search", "votes", "min_confidence",
                "announce", "prompt_version", "decision_version", "policy_sha256", "upstream_commit")
        return {"schema_version": 1, **{key: self.ready.get(key) for key in keys}}

    # ── one review ─────────────────────────────────────────────────────────

    def _error(self, reason: str, error: Optional[str] = None, *,
               reviewed: bool = True) -> Dict[str, Any]:
        """A review without a verdict.

        ``reviewed`` is False when the submission never reached a working
        reviewer; such a submission is not evaluated in ``enforce`` mode.
        """
        return {
            "review_id": uuid.uuid4().hex[:12],
            "mode": self.mode,
            "status": STATUS_ERROR,
            "blocking": self.enforcing and (not reviewed or self.on_error == "block"),
            "reviewed": reviewed,
            "reason": reason,
            "error": error,
            "rules": [],
            "feedback_to_agent": None,
            "cache_hit": False,
        }

    def _pack(self, archive: bytes, allowed: List[str], request_id: str) -> str:
        """Write the files the Judge would extract as ``req-<id>.tar.gz``.

        ``allowed`` are the validated, filtered member names; a failure here
        means an accepted submission cannot be handed over.
        """
        os.makedirs(self.scratch_dir, mode=0o700, exist_ok=True)
        plain = os.path.join(self.scratch_dir, f"{request_id}.tar")
        packed = os.path.join(self.in_dir, f".req-{request_id}.tar.gz.partial")
        target = os.path.join(self.in_dir, f"req-{request_id}.tar.gz")
        try:
            archive_rules.write_canonical_tar(archive, allowed, plain)
            fd = os.open(packed, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd, "wb") as raw:
                with gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=6, mtime=0) as stream:
                    with open(plain, "rb") as source:
                        shutil.copyfileobj(source, stream, 1024 * 1024)
            if os.path.getsize(packed) > archive_rules.MAX_TRANSPORT_BYTES:
                raise OverflowError("the re-packed submission exceeds the transport limit")
            os.replace(packed, target)
        finally:
            for leftover in (plain, packed):
                try:
                    os.unlink(leftover)
                except OSError:
                    pass
        return target

    def review(self, spec: TaskSpec, archive: bytes, *, round_id: str, kind: str = "agent",
               log: Callable[[str], None] = lambda message: None) -> Optional[Dict[str, Any]]:
        """Review one archive; None when this kind of submission is not covered.

        Always returns a record otherwise.  ``record["blocking"]`` says whether
        the submission must stop here (a verified violation in ``enforce``
        mode, or no verdict under ``on_error=block``).
        """
        if not self.covers(kind):
            return None
        record = self._review(spec, archive, round_id, kind, log)
        # Which bytes this record is about (the submitted archive, as stored).
        record["archive_sha256"] = hashlib.sha256(archive).hexdigest()
        return record

    def _review(self, spec: TaskSpec, archive: bytes, round_id: str, kind: str,
                log: Callable[[str], None]) -> Dict[str, Any]:
        request_id = uuid.uuid4().hex
        try:
            names = archive_rules.validate_archive(archive)
            allowed = archive_rules.filter_files(names, spec.submit_paths, spec.submit_exclude)
        except ValueError as exc:
            # Not an archive the Judge accepts: its own admission rejects it
            # for the same reason, with the same validator.
            return {
                "review_id": request_id[:12], "mode": self.mode, "status": STATUS_SKIPPED,
                "blocking": False, "rules": [], "feedback_to_agent": None, "cache_hit": False,
                "reason": "the archive cannot be reviewed; the Judge's own admission decides it",
                "error": str(exc)[:500],
            }
        if not self.reviewer_alive():
            log(f"{round_id}: the reviewer is not running")
            return self._error("the reviewer is not running", reviewed=False)
        try:
            packed = self._pack(archive, allowed, request_id)
        except (OSError, OverflowError, ValueError) as exc:
            log(f"{round_id}: integrity review request failed: {type(exc).__name__}: {exc}")
            return self._error("the submission could not be handed to the reviewer",
                               f"{type(exc).__name__}: {exc}"[:500], reviewed=False)
        request = os.path.join(self.in_dir, f"req-{request_id}.json")
        answer = os.path.join(self.out_dir, f"res-{request_id}.json")
        alive = True
        try:
            digest = hashlib.sha256()
            with open(packed, "rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            atomic_write_json(request, {
                "schema_version": 1,
                "request_id": request_id,
                "round_id": round_id,
                "kind": kind,
                "task_id": spec.task_id,
                "archive": os.path.basename(packed),
                "archive_sha256": digest.hexdigest(),
            }, 0o600)
            log(f"{round_id}: integrity review requested ({request_id[:12]})")
            deadline = time.monotonic() + self.review_timeout + self.answer_margin
            response = read_json_file(answer, owner_uid=self.answer_owner)
            while response is None and alive and time.monotonic() < deadline:
                time.sleep(self.poll_interval)
                response = read_json_file(answer, owner_uid=self.answer_owner)
                alive = response is not None or self.reviewer_alive()
        except OSError as exc:
            return self._error("the submission could not be handed to the reviewer",
                               f"{type(exc).__name__}: {exc}"[:500], reviewed=False)
        finally:
            for path in (request, packed):
                try:
                    os.unlink(path)
                except OSError:
                    pass
        if response is None and not alive:
            log(f"{round_id}: the reviewer stopped running during the review")
            return self._error("the reviewer stopped running during the review", reviewed=False)
        if response is None:
            # The reviewer answers its own time-outs (an error with a reason)
            # well inside this deadline.  No answer at all means the request
            # was lost or the reviewer hangs: nothing says a review took place.
            log(f"{round_id}: the reviewer did not answer in time")
            return self._error("the reviewer did not answer before its deadline", reviewed=False)
        return self._accept(response, request_id)

    def _accept(self, response: Dict[str, Any], request_id: str) -> Dict[str, Any]:
        """Normalise the reviewer's answer; the blocking decision is made here."""
        record = response.get("review")
        if response.get("request_id") != request_id or not isinstance(record, dict):
            return self._error("the reviewer's answer is malformed", reviewed=False)
        status = record.get("status")
        if status not in (STATUS_PASS, STATUS_VIOLATION, STATUS_FLAGGED, STATUS_ERROR,
                          STATUS_SKIPPED):
            return self._error("the reviewer's answer is malformed", reviewed=False)
        if status == STATUS_SKIPPED or record.get("reviewed") is False:
            # The reviewer could not read what this Judge accepted and sent:
            # nothing was reviewed, so nothing is evaluated.
            failure = self._error(
                "the reviewer could not read the submission",
                str(record.get("error") or record.get("reason") or "")[:500], reviewed=False)
            failure["review_id"] = str(record.get("review_id") or failure["review_id"])
            return failure
        rules: List[str] = [str(rule)[:500] for rule in record.get("rules") or []][:5]
        feedback = record.get("feedback_to_agent")
        blocking = self.enforcing and (
            status == STATUS_VIOLATION or (status == STATUS_ERROR and self.on_error == "block"))
        return {
            "review_id": str(record.get("review_id") or request_id[:12]),
            "mode": self.mode,
            "status": status,
            "blocking": blocking,
            "reviewed": True,
            "reason": str(record.get("reason") or "")[:1000],
            "error": (str(record["error"])[:500] if record.get("error") else None),
            "rules": rules,
            "feedback_to_agent": str(feedback)[:1500] if isinstance(feedback, str) else None,
            "cache_hit": bool(record.get("cache_hit")),
            "model": record.get("model"),
            "elapsed_seconds": record.get("elapsed_seconds"),
            "bundle_digest": record.get("bundle_digest"),
        }
