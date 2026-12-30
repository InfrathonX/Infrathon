"""Judge sidecar: admits ``sforge-submit`` rounds and evaluates them.

Transport
---------
The sidecar has no network (``network_mode: none``), exactly like an SForge
Judge.  It talks to the Work container through two volumes:

``/infrathon/inbox``   Work writes ``req-<id>.tar.gz``; read-only here.
``/infrathon/outbox``  results and history; written here, read-only in Work.

Candidate code runs in this container as an unprivileged account.  The parent
directory of both volumes is made root-only at start-up, so candidate code can
neither write to them nor open files on them (an open file on a shared volume
is enough for a lock-based signalling channel to the Work container), and
there is no network: hidden inputs cannot leave the Judge.

Admission rules mirror ``sforge serve``: one evaluation at a time, an optional
submission budget and a cooldown measured from the previous accepted submit.

Before an accepted submission reaches the GPU it passes the LLM integrity
review (:mod:`review_gate`), as in SForge: a rejected submission is recorded
without a score, the Work container is not paused and nothing is evaluated.
"""

from __future__ import annotations

import hashlib
import os
import re
import stat
import sys
import threading
import time
import traceback
import uuid
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional

from . import archive as archive_rules
from . import gpu, grading
from .evaluate import JudgeCleanupUnknown, _write_json, evaluate_archive, save_submission
from .pause import WorkLease, WorkPauser
from .reset import Pristine, become_subreaper, stop_candidate_processes
from .review_gate import ReviewGate, ReviewUnavailable, is_blocking
from .review_gate import summary as review_summary
from .spec import (CONTROL_DIR, EXPORT_DIR, INBOX_DIR, OUTBOX_DIR, REVIEW_CONFIG_NAME,
                   REVIEW_IN_DIR, REVIEW_OUT_DIR, STATE_DIR, TaskSpec, load_spec)
from .transport import atomic_write_json, make_private_parent, read_regular_file

REQUEST_RE = re.compile(r"^req-([0-9a-f]{32})(?:\.public)?\.tar\.gz$")
SCAN_INTERVAL = 0.5
SERVER_LOG_LIMIT = 8 * 1024 * 1024
# Allow for reset, GPU idle wait, packaging and cleanup outside eval_cmd.
HANDOFF_MARGIN_SECONDS = 1200


_atomic_write = atomic_write_json


def read_request(path: str, owner_uid: Optional[int] = None) -> bytes:
    """Read an untrusted inbox file without following links or blocking.

    With ``owner_uid`` the file must belong to that account.
    """
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError as exc:
        raise ValueError("request file cannot be opened") from exc
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("request is not a regular file")
        if owner_uid is not None and info.st_uid != owner_uid:
            raise ValueError("request file has an unexpected owner")
        if info.st_size > archive_rules.MAX_BYTES:
            raise ValueError("submission archive exceeds the compressed size limit")
        chunks: List[bytes] = []
        remaining = archive_rules.MAX_BYTES + 1
        while remaining > 0:
            chunk = os.read(fd, min(1024 * 1024, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        data = b"".join(chunks)
    finally:
        os.close(fd)
    if len(data) > archive_rules.MAX_BYTES:
        raise ValueError("submission archive exceeds the compressed size limit")
    return data


def _gpu_ids(name: str) -> List[str]:
    return [part.strip() for part in os.environ.get(name, "").split(",") if part.strip()]


class JudgeServer:
    def __init__(self, spec: TaskSpec) -> None:
        self.spec = spec
        self.run_id = os.environ.get("INFRATHON_RUN_ID") or "harbor-" + uuid.uuid4().hex[:16]
        # Fresh even when the operator reuses a run ID. Only Work PID 1 can
        # write the corresponding acknowledgement in its private directory.
        self.seal_id = uuid.uuid4().hex
        self.lock = threading.Lock()
        self.entries: List[Dict[str, Any]] = []
        self.seen: set = set()
        self.next_round = 1
        self.next_public = 1
        self.last_submit: Optional[float] = None
        self.inflight: Optional[str] = None
        self.inflight_round: Optional[str] = None
        self.work_paused = False
        self.paused_digest: Optional[str] = None
        self.closed = False
        self.close_reported = False
        # Set when the container could not be returned to a clean state; no
        # further round can be trusted after that.
        self.untrusted: Optional[str] = None
        self.closing_state: Dict[str, Any] = {}
        work, judge = _gpu_ids("INFRATHON_WORK_GPU"), _gpu_ids("INFRATHON_JUDGE_GPU")
        self.shared_gpu = bool(set(work) & set(judge))
        self.pauser: Optional[WorkPauser] = None
        # None when the integrity review is switched off for this run.
        self.gate: Optional[ReviewGate] = None
        self.pristine = Pristine(
            os.path.join(STATE_DIR, "pristine"),
            explicit_paths=(spec.cwd, "/logs/verifier", *spec.judge.reset_paths),
            scan=spec.judge.reset_scan,
            max_bytes=spec.judge.reset_max_bytes,
            protected=(STATE_DIR, "/infrathon", "/opt/infrathon", "/tests", "/run/infrathon"),
        )

    # ── logging and published state ────────────────────────────────────────

    def log(self, message: str) -> None:
        line = f"{time.strftime('%Y-%m-%dT%H:%M:%S%z')} {message}"
        print(line, flush=True)
        try:
            with open(os.path.join(EXPORT_DIR, "server.log"), "ab") as stream:
                remaining = SERVER_LOG_LIMIT - stream.tell()
                if remaining > 0:
                    stream.write((line + "\n").encode("utf-8", "replace")[:remaining])
        except OSError:
            pass

    def _agent_history(self) -> Dict[str, Any]:
        entries = [
            {k: v for k, v in entry.items() if k != "integrity_review"}
            for entry in self.entries
        ]
        best = grading.select_best(
            entries, self.spec.judge.score_direction, self.spec.judge.selection
        )
        return {
            "run_id": self.run_id,
            "best_score": best["best_score"],
            "best_pass_rate": best["best_pass_rate"],
            "best_round": best["best_round"],
            "agent_submissions": len(entries),
            "auto_submissions": 0,
            "entries": entries,
        }

    def publish(self) -> None:
        with self.lock:
            agent_view = self._agent_history()
            full = {
                "schema_version": 1,
                "task_id": self.spec.task_id,
                "run_id": self.run_id,
                "score_direction": self.spec.judge.score_direction,
                "selection": self.spec.judge.selection,
                "shared_gpu": self.shared_gpu,
                "work_guard": True,
                "work_pause": self.pauser is not None,
                "gpu_idle_check": gpu.check_mode(),
                "entries": list(self.entries),
            }
        _atomic_write(os.path.join(EXPORT_DIR, "history.json"), full, 0o600)
        _atomic_write(os.path.join(OUTBOX_DIR, "history.json"), agent_view, 0o644)

    def set_result(self, submission_id: str, **fields: Any) -> None:
        payload = {"submission_id": submission_id, **fields}
        _atomic_write(os.path.join(OUTBOX_DIR, "results", f"{submission_id}.json"), payload, 0o644)

    # ── startup ────────────────────────────────────────────────────────────

    def start(self) -> None:
        if self.spec.judge.host_adapter:
            from .dispatch import SOCKET_PATH
            if not stat.S_ISSOCK(os.lstat(SOCKET_PATH).st_mode):
                raise RuntimeError("Start this task with tests/host_runner.py")
        for path, mode in ((STATE_DIR, 0o700), (EXPORT_DIR, 0o700), (CONTROL_DIR, 0o700),
                           (os.path.join(EXPORT_DIR, "rounds"), 0o700)):
            os.makedirs(path, mode=mode, exist_ok=True)
            os.chmod(path, mode)
        os.makedirs(os.path.join(OUTBOX_DIR, "results"), mode=0o755, exist_ok=True)
        os.chown(OUTBOX_DIR, 0, 0)
        os.chmod(OUTBOX_DIR, 0o755)
        make_private_parent(INBOX_DIR, OUTBOX_DIR, REVIEW_IN_DIR, REVIEW_OUT_DIR)
        # Fails here, before any submission is accepted, when the mandatory
        # review cannot run.
        self.gate = ReviewGate.connect()
        _atomic_write(os.path.join(EXPORT_DIR, REVIEW_CONFIG_NAME),
                      self.gate.describe() if self.gate else {"schema_version": 1, "mode": "off"},
                      0o600)
        if not become_subreaper():
            raise RuntimeError("cannot track orphaned Judge processes")
        roots = self.pristine.capture()
        self.log(f"pristine snapshot covers {len(roots)} path(s): {roots}")
        pause_mode = os.environ.get("INFRATHON_WORK_PAUSE", "auto").lower()
        if pause_mode not in ("0", "off", "false"):
            self.pauser = WorkPauser.detect()
            if self.pauser is None and pause_mode not in ("", "auto"):
                raise RuntimeError("Docker pause requested but Work could not be identified safely")
        if self.pauser is not None and self.pauser.state() == "paused":
            if not self.pauser.unpause():
                raise RuntimeError("could not restore Work on startup")
        # Requests that predate this process belong to no round.
        self.seen.update(self._request_ids())
        self.publish()
        _atomic_write(os.path.join(OUTBOX_DIR, "ready"), {
            "task_id": self.spec.task_id,
            "run_id": self.run_id,
            "cooldown_seconds": self.spec.cooldown_seconds,
            "max_submissions": self.spec.max_submissions,
            "shared_gpu": self.shared_gpu,
            "work_guard": True,
            "seal_id": self.seal_id,
            "drain_before_submit": self.shared_gpu and self.spec.gpu.required,
            "work_pause": self.pauser is not None,
            "eval_timeout": self.spec.judge.eval_timeout,
            # Present when the agent has been told its submissions are
            # reviewed (SForge announces an enforcing review in the prompt
            # and nothing else); a submission may spend this long in review
            # before its evaluation starts.
            "integrity_review": {
                "mode": self.gate.mode,
                "review_timeout_seconds": int(self.gate.review_timeout),
            } if self.gate is not None and self.gate.announced("agent") else None,
        }, 0o644)
        self.log(
            f"ready: task={self.spec.task_id} run={self.run_id} shared_gpu={self.shared_gpu} "
            f"work_pause={self.pauser is not None} gpu_idle_check={gpu.check_mode()} "
            f"integrity_review={self.gate.mode if self.gate else 'off'}"
        )

    # ── admission ──────────────────────────────────────────────────────────

    def _request_ids(self) -> List[str]:
        try:
            names = os.listdir(INBOX_DIR)
        except OSError:
            return []
        return [m.group(1) for m in (REQUEST_RE.match(name) for name in sorted(names)) if m]

    def _reject(self, submission_id: str, http_status: int, detail: str) -> None:
        self.log(f"rejected {submission_id}: {detail}")
        self.set_result(submission_id, status="rejected", http_status=http_status, detail=detail)

    def admit(self, submission_id: str) -> None:
        spec = self.spec
        public_path = os.path.join(INBOX_DIR, f"req-{submission_id}.public.tar.gz")
        public = os.path.lexists(public_path)
        if public and not spec.judge.public_eval_cmd:
            return self._reject(submission_id, 400, "task has no public evaluator")
        with self.lock:
            if self.closed:
                return self._reject(submission_id, 403, "submission admission is closed")
            if self.untrusted:
                return self._reject(
                    submission_id, 503,
                    "The Judge could not be returned to a clean state after an earlier "
                    "round, so no further evaluation is possible in this run.")
            if self.inflight is not None:
                return self._reject(
                    submission_id, 429, "an agent submission is already queued or running")
            if not public and spec.max_submissions is not None and self.next_round > spec.max_submissions:
                return self._reject(
                    submission_id, 429,
                    f"Submission budget exhausted ({spec.max_submissions}/{spec.max_submissions} used)")
            if not public and spec.cooldown_seconds is not None and self.last_submit is not None:
                elapsed = time.monotonic() - self.last_submit
                if elapsed < spec.cooldown_seconds:
                    wait = int(spec.cooldown_seconds - elapsed) + 1
                    return self._reject(
                        submission_id, 429,
                        f"Submission cooldown active — wait {wait}s before next submission. "
                        "Continue working on improvements and submit again later.")
        try:
            archive = read_request(public_path if public else
                                   os.path.join(INBOX_DIR, f"req-{submission_id}.tar.gz"))
        except ValueError as exc:
            return self._reject(submission_id, 400, f"submission was not accepted: {exc}")
        # On shared devices, Work may still own CUDA contexts here. PID 1
        # removes background jobs on handoff. evaluate_archive requires idle
        # devices after that handoff, before the first measurement.
        if spec.gpu.required and not self.shared_gpu and gpu.check_mode() == "enforce":
            gpus = gpu.query()
            if not gpu.is_idle(gpus, spec.gpu.idle_memory_mib):
                return self._reject(
                    submission_id, 409, f"Evaluation GPU is busy ({gpu.describe(gpus)}). "
                    "The evaluation GPU is in use by another workload.")
        if (self.gate is not None and self.gate.enforcing and self.gate.covers("agent")
                and not self.gate.reviewer_alive()):
            # Nothing may run unreviewed, and a round spent on a submission
            # that cannot be reviewed would only use up the agent's budget.
            return self._reject(
                submission_id, 503,
                "Evaluation infrastructure is not ready, so the submission was not "
                "accepted. It does not count as a submission; submit again later.")
        with self.lock:
            if self.closed or self.inflight is not None:
                return self._reject(
                    submission_id, 429, "an agent submission is already queued or running")
            remaining = None
            if public:
                round_id = f"public-{self.next_public}"
                self.next_public += 1
            else:
                round_id = f"{spec.interactive_round_prefix}-{self.next_round}"
                if spec.max_submissions is not None:
                    remaining = spec.max_submissions - self.next_round
                self.next_round += 1
                self.last_submit = time.monotonic()
            self.inflight = submission_id
            self.inflight_round = round_id
        submitted_at = time.time()
        try:
            self.set_result(submission_id, status="queued", round_id=round_id,
                            remaining_submissions=remaining)
            self.log(f"accepted {submission_id} as {round_id} ({len(archive)} bytes)")
            threading.Thread(
                target=self._run_round, name=round_id, daemon=True,
                args=(submission_id, round_id, archive, submitted_at, remaining),
            ).start()
        except Exception as exc:
            self.log(f"{round_id}: could not start: {type(exc).__name__}: {exc}")
            self._finish_round(submission_id, round_id, archive, None,
                               "Evaluation infrastructure failed before grading completed",
                               remaining)

    def _run_round(self, submission_id: str, round_id: str, archive: bytes,
                   submitted_at: float, remaining: Optional[int]) -> None:
        report: Optional[Dict[str, Any]] = None
        error: Optional[str] = None
        review: Optional[Dict[str, Any]] = None
        public = round_id.startswith("public-")
        out_dir = os.path.join(EXPORT_DIR, "public" if public else "rounds", round_id)
        try:
            # Archive first. A failed handoff must leave the same input for
            # inspection as a completed round, without awarding it a score.
            save_submission(out_dir, archive)
            self.set_result(submission_id, status="running", round_id=round_id,
                            remaining_submissions=remaining)
            # The review needs no GPU and the archive cannot change any more,
            # so the Work container keeps running while it is reviewed.
            review = self._integrity_review(round_id, archive, out_dir)
            if is_blocking(review):
                report = grading.integrity_report(self.spec.task_id, submission_id, review)
                report["submitted_at"] = submitted_at
                _write_json(os.path.join(out_dir, "report.json"), report)
            else:
                with self._exclusive_round(submission_id, round_id):
                    report = evaluate_archive(
                        self.spec, archive, submission_id=submission_id, run_id=self.run_id,
                        round_id=round_id, phase="public" if public else "interactive", out_dir=out_dir,
                        pristine=self.pristine, submitted_at=submitted_at,
                    )
        except Exception as exc:
            report = None
            error = "Evaluation infrastructure failed before grading completed"
            self.log(f"{round_id}: {type(exc).__name__}: {exc}\n{traceback.format_exc()}")
            if self.untrusted:
                # The runner may have written a provisional score before
                # cleanup failed. Neither the audit file nor history may use it.
                error = "Could not verify isolation after evaluation"
            try:
                _write_json(os.path.join(out_dir, "report.json"),
                            grading.infrastructure_report(self.spec.task_id, submission_id, error))
            except OSError as write_error:
                self.log(f"{round_id}: could not record failure: {write_error}")
        finally:
            self._finish_round(submission_id, round_id, archive, report, error, remaining,
                               review=review)

    @contextmanager
    def _exclusive_round(self, submission_id: str, round_id: str) -> Iterator[None]:
        """Transfer execution to the Judge until all evaluation processes are gone."""
        if self._work_stopped():
            # Harbor stopped Work during review. Finish the accepted round.
            yield
            return
        lease = WorkLease(INBOX_DIR)
        pause_attempted = False
        try:
            try:
                state = lease.hold(submission_id, self.spec.judge.eval_timeout + HANDOFF_MARGIN_SECONDS,
                                   backup=self.pauser is not None)
                self.log(f"{round_id}: Work {state}")
            except OSError:
                if not self._work_stopped(wait=True):
                    raise
            if self.pauser is not None and lease.held:
                path = os.path.join(lease.directory, "paused.tar.gz")
                self.paused_digest = hashlib.sha256(read_request(path, owner_uid=0)).hexdigest()
                pause_attempted = True
                self.work_paused = self.pauser.pause()
                self.log(f"{round_id}: work container paused={self.work_paused}")
                if not self.work_paused:
                    raise RuntimeError("Docker pause was not confirmed; evaluation cancelled")
            try:
                yield
            except JudgeCleanupUnknown as exc:
                self.untrusted = str(exc)
                raise
        finally:
            try:
                self._return_work(lease, round_id, pause_attempted)
            except Exception as exc:
                self.untrusted = f"{type(exc).__name__}: {exc}"
                self.log(f"{round_id}: cleanup error: {self.untrusted}; admission stops")
                raise
            finally:
                # If no release was sent, closing the socket makes PID 1
                # terminate Work rather than let it overlap a dirty Judge.
                lease.close()

    def _return_work(self, lease: WorkLease, round_id: str, pause_attempted: bool) -> None:
        # This check also covers exceptions outside evaluate_archive and
        # orphaned root helpers in separate sessions.
        try:
            left = stop_candidate_processes()
            if left:
                raise RuntimeError(f"{len(left)} Judge process(es) survived cleanup")
            self.pristine.clear_scratch()
            self.log(f"{round_id}: Judge cleanup verified")
        finally:
            if pause_attempted:
                # Only wakes the controller. Agent processes are still stopped.
                self._unpause_container(round_id)
        if self.untrusted:
            raise JudgeCleanupUnknown(self.untrusted)
        try:
            lease.release()
        except OSError:
            if not self._work_stopped(wait=True):
                raise
        self.log(f"{round_id}: Work handoff complete")

    def _integrity_review(self, round_id: str, archive: bytes,
                          out_dir: str) -> Optional[Dict[str, Any]]:
        """Ask the reviewer about one accepted submission and keep its answer."""
        if self.gate is None:
            return None
        review = self.gate.review(self.spec, archive, round_id=round_id, kind="agent",
                                  log=self.log)
        if review is None:
            return None
        _write_json(os.path.join(out_dir, "integrity_review.json"), review)
        self.log(f"{round_id}: integrity review {review.get('status')} "
                 f"(blocking={review.get('blocking')}, cache_hit={review.get('cache_hit')})")
        return review

    def _work_stopped(self, wait: bool = False) -> bool:
        # Harbor still runs drain if either the main collect hook or Docker
        # stop failed. A close request alone is never proof of isolation.
        deadline = time.monotonic() + (5.0 if wait else 0)
        while not self.closed and not os.path.exists(os.path.join(CONTROL_DIR, "close")):
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.1)
        try:
            ack = read_regular_file(os.path.join(INBOX_DIR, ".work-guard", "sealed"),
                                    max_bytes=32, owner_uid=0)
            if ack == self.seal_id.encode("ascii"):
                return True
        except (OSError, ValueError):
            pass
        # Docker pause can prevent the root collect hook from running.
        # In that case require the exact Work container to have exited.
        return self.pauser is not None and self.pauser.state() in ("exited", "dead")

    def _unpause_container(self, round_id: str) -> None:
        """Docker unpause only wakes PID 1; the Agent still needs release."""
        assert self.pauser is not None
        state = self.pauser.state()
        if state == "paused":
            restored = self.pauser.unpause()
            self.log(f"{round_id}: work container unpaused={restored}")
            if not restored and not self._work_stopped(wait=True):
                raise RuntimeError("Docker unpause was not confirmed")
        elif (self.work_paused or state != "running") and not self._work_stopped(wait=True):
            raise RuntimeError(f"unexpected Work state after pause: {state}")
        if not self._work_stopped():
            self.work_paused = False
            self.paused_digest = None

    def _finish_round(self, submission_id: str, round_id: str, archive: bytes,
                      report: Optional[Dict[str, Any]], error: Optional[str],
                      remaining: Optional[int],
                      review: Optional[Dict[str, Any]] = None) -> None:
        """Record the round and free the evaluation slot, whatever happened."""
        if report is None and error is None:
            error = "Evaluation infrastructure failed before grading completed"
        extra: Dict[str, Any] = {"archive_sha256": hashlib.sha256(archive).hexdigest(),
                                 "archive_size": len(archive)}
        if review is not None:
            # Kept in the run record only; the agent's history omits it.
            extra["integrity_review"] = review_summary(review)
        entry = grading.history_entry(
            submission_id=submission_id, task_id=self.spec.task_id, round_id=round_id,
            report=report, error=error, status="completed" if report else "error",
            extra=extra,
        )
        with self.lock:
            # Public diagnostics have separate evidence and can never win a trial.
            if not round_id.startswith("public-"):
                self.entries.append(entry)
            self.inflight = None
            self.inflight_round = None
        try:
            self.publish()
            if report is not None:
                self.log(f"{round_id}: valid={report.get('valid')} score={report.get('score')}")
                self.set_result(submission_id, status="completed", round_id=round_id,
                                remaining_submissions=remaining, report=report, error=None)
            else:
                self.set_result(submission_id, status="error", round_id=round_id,
                                remaining_submissions=remaining, report=None, error=error)
        except Exception as exc:
            self.log(f"{round_id}: could not publish the result: {type(exc).__name__}: {exc}")

    # ── close ──────────────────────────────────────────────────────────────

    def _check_close(self) -> None:
        if not self.closed and os.path.exists(os.path.join(CONTROL_DIR, "close")):
            with self.lock:
                self.closed = True
                self.closing_state = {
                    "inflight_round": self.inflight_round,
                    "work_paused_at_close": self.work_paused,
                    "paused_snapshot_sha256": self.paused_digest if self.work_paused else None,
                }
            self.log(f"admission closed: {self.closing_state}")
        if self.closed and not self.close_reported:
            with self.lock:
                idle = self.inflight is None
            if idle:
                self.publish()
                _atomic_write(os.path.join(EXPORT_DIR, "closed.json"), {
                    "closed_at": time.time(),
                    "run_id": self.run_id,
                    "rounds": self.next_round - 1,
                    **self.closing_state,
                }, 0o600)
                self.close_reported = True
                self.log("run record exported")

    def serve_forever(self) -> None:
        while True:
            try:
                self._check_close()
                for submission_id in self._request_ids():
                    if submission_id not in self.seen:
                        self.seen.add(submission_id)
                        self.admit(submission_id)
            except Exception as exc:
                self.log(f"server loop error: {type(exc).__name__}: {exc}\n{traceback.format_exc()}")
            time.sleep(SCAN_INTERVAL)


def main(argv: Optional[List[str]] = None) -> int:
    if os.geteuid() != 0:
        print("the Judge sidecar must run as root", file=sys.stderr)
        return 2
    server = JudgeServer(load_spec())
    os.makedirs(EXPORT_DIR, mode=0o700, exist_ok=True)
    try:
        server.start()
    except ReviewUnavailable as exc:
        server.log(f"refusing to start: {exc}")
        return 3
    server.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
