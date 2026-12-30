"""Evaluate one submission archive inside the Judge image.

This is the Harbor-side equivalent of ``judge_submission`` in
``sforge/harness/run_evaluation.py``.  The steps and their order are the same:

1. validate the archive and filter it through ``submit_paths``/``submit_exclude``;
2. install the root-only evaluation context the task verifier requires;
3. extract the allowed files into the task ``cwd`` as root and pin mtimes to 0;
4. run ``judge.eval_cmd`` under the task time limit;
5. keep the private evidence files and grade the structured result.

The one difference is step 0: SForge started a new container per submission,
here the caller passes a :class:`~infrathon_runtime.reset.Pristine` snapshot
that returns the long-lived sidecar to its image state first.  The separate
final verifier runs in a new container and passes ``pristine=None``.
"""

from __future__ import annotations

import hashlib
import json
import os
import selectors
import shutil
import signal
import stat
import subprocess
import time
from dataclasses import replace
from typing import Any, Dict, List, Optional

from . import archive as archive_rules
from . import gpu, grading
from .reset import Pristine, stop_candidate_processes
from .spec import TaskSpec
from .transport import atomic_write_bytes

CONTEXT_PATH = "/tmp/.sforge-evaluation-context.json"
PRIVATE_CONTEXT_ENV_PREFIX = "INFRATHON_PRIVATE_CONTEXT_"
PRIVATE_ARTIFACT_MAX_BYTES = 64 * 1024 * 1024
OUTPUT_MAX_BYTES = 64 * 1024 * 1024
PHASES = ("interactive", "final", "public")


class JudgeCleanupUnknown(RuntimeError):
    """An external evaluation may still be running. Do not hand Work back."""


def _write_private(path: str, data: bytes, mode: int = 0o600) -> None:
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, mode)
    try:
        os.fchmod(fd, mode)
        if os.geteuid() == 0:
            os.fchown(fd, 0, 0)
        with os.fdopen(fd, "wb", closefd=False) as stream:
            stream.write(data)
    finally:
        os.close(fd)


def _write_json(path: str, payload: Any) -> None:
    temporary = path + ".tmp"
    _write_private(temporary, (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode())
    os.replace(temporary, path)


def build_context(
    spec: TaskSpec,
    *,
    submission_id: str,
    run_id: str,
    round_id: str,
    phase: str,
    archive_sha256: str,
    candidate_version: Optional[int] = None,
) -> Dict[str, Any]:
    private: Dict[str, Any] = dict(spec.judge.private_context)
    for key, value in os.environ.items():
        if key.startswith(PRIVATE_CONTEXT_ENV_PREFIX):
            private[key[len(PRIVATE_CONTEXT_ENV_PREFIX):]] = value
    private["EVALUATION_PHASE"] = phase
    private["ARCHIVE_SHA256"] = archive_sha256
    payload: Dict[str, Any] = {
        "schema_version": 1,
        "submission_id": submission_id,
        "run_id": run_id,
        "round_id": round_id,
        "private": private,
    }
    if candidate_version is not None:
        payload["candidate_version"] = int(candidate_version)
    return payload


def _eval_script(eval_cmd: str) -> str:
    return "\n".join([
        "#!/bin/bash",
        "set -uxo pipefail",
        f'echo "{grading.START_TEST_OUTPUT}"',
        f"{eval_cmd} 2>&1",
        "EXIT_CODE=$?",
        f'echo "{grading.END_TEST_OUTPUT}"',
        'echo "Exit code: $EXIT_CODE"',
        'exit "$EXIT_CODE"',
    ]) + "\n"


def _eval_environment() -> Dict[str, str]:
    # Control variables of this runtime, including private-context values,
    # must not be inherited by the task verifier or by candidate code.
    return {key: value for key, value in os.environ.items() if not key.startswith("INFRATHON_")}


def _normalize_mtimes(cwd: str, allowed: List[str]) -> None:
    touched = set()
    for name in allowed:
        parts = name.split("/")
        for depth in range(len(parts), 0, -1):
            relative = "/".join(parts[:depth])
            if relative in touched:
                continue
            touched.add(relative)
            os.utime(os.path.join(cwd, relative), (0, 0), follow_symlinks=False)


def _extract(spec: TaskSpec, archive: bytes, allowed: List[str], out_dir: str) -> None:
    """Extract the allowed files into the task ``cwd`` as root.

    ``tar`` is given an archive this runtime wrote from the validated members,
    never the submitted bytes (see :func:`archive.write_canonical_tar`).
    """
    _write_private(
        os.path.join(out_dir, "allowed_files.txt"),
        b"\0".join(name.encode("utf-8") for name in allowed) + b"\0",
    )
    canonical = os.path.join(out_dir, ".extract.tar")
    try:
        os.unlink(canonical)
    except FileNotFoundError:
        pass
    try:
        archive_rules.write_canonical_tar(archive, allowed, canonical)
        result = subprocess.run(
            ["tar", "xf", canonical, "--no-same-owner"],
            cwd=spec.cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
    finally:
        try:
            os.unlink(canonical)
        except OSError:
            pass
    if result.returncode != 0:
        raise RuntimeError(
            "Archive extraction failed: " + result.stdout.decode("utf-8", "replace")[-2000:]
        )
    _normalize_mtimes(spec.cwd, allowed)


def _run_eval(spec: TaskSpec, out_dir: str, timeout: int) -> Dict[str, Any]:
    script_path = os.path.join(out_dir, "eval.sh")
    _write_private(script_path, _eval_script(spec.judge.eval_cmd).encode(), 0o700)
    output_path = os.path.join(out_dir, "test_output.txt")
    _write_private(output_path, b"")
    workdir = spec.judge.workdir if os.path.isdir(spec.judge.workdir) else "/"
    started = time.monotonic()
    timed_out = False
    overflow = False
    size = 0
    with open(output_path, "ab") as output:
        process = subprocess.Popen(
            ["/bin/bash", script_path],
            cwd=workdir, env=_eval_environment(),
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        assert process.stdout is not None
        try:
            # Never give a descendant a writable handle to the evidence
            # file. Do not wait for EOF from a detached helper, either.
            with selectors.DefaultSelector() as selector:
                selector.register(process.stdout, selectors.EVENT_READ)
                while True:
                    remaining = started + timeout - time.monotonic()
                    if remaining <= 0:
                        timed_out = True
                        break
                    exited = process.poll() is not None
                    if not selector.select(0 if exited else min(remaining, 0.1)):
                        if exited:
                            break
                        continue
                    chunk = os.read(process.stdout.fileno(), 64 * 1024)
                    if not chunk:
                        try:
                            process.wait(timeout=max(0, started + timeout - time.monotonic()))
                        except subprocess.TimeoutExpired:
                            timed_out = True
                        break
                    output.write(chunk[:OUTPUT_MAX_BYTES - size])
                    size += len(chunk)
                    if size > OUTPUT_MAX_BYTES:
                        overflow = True
                        break
        finally:
            process.stdout.close()
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait(timeout=5)
    elapsed = time.monotonic() - started
    with open(output_path, "rb") as stream:
        raw_output = stream.read(OUTPUT_MAX_BYTES).decode("utf-8", "replace")
    return {"exit_code": process.returncode, "timed_out": timed_out, "elapsed": elapsed,
            "output_limit_exceeded": overflow, "output": raw_output}


def _collect_private_artifacts(spec: TaskSpec, out_dir: str) -> Optional[str]:
    """Copy private evidence into ``out_dir/private``; return an error or None."""
    target_dir = os.path.join(out_dir, "private")
    os.makedirs(target_dir, mode=0o700, exist_ok=True)
    optional = set(spec.judge.optional_private_artifact_paths)
    paths = list(dict.fromkeys((*spec.judge.private_artifact_paths, *optional)))
    for index, path in enumerate(paths):
        try:
            info = os.lstat(path)
        except OSError:
            if path in optional:
                continue
            return f"private artifact is missing: {path}"
        if not stat.S_ISREG(info.st_mode) or info.st_size > PRIVATE_ARTIFACT_MAX_BYTES:
            if path in optional:
                continue
            return f"private artifact is not an admissible regular file: {path}"
        target = os.path.join(target_dir, f"{index:02d}-{os.path.basename(path)}")
        shutil.copyfile(path, target, follow_symlinks=False)
        os.chmod(target, 0o600)
    return None


def save_submission(out_dir: str, archive: bytes) -> None:
    """Keep the original bytes even if review or the Work handoff fails."""
    os.makedirs(out_dir, mode=0o700, exist_ok=True)
    atomic_write_bytes(os.path.join(out_dir, "submission.tar.gz"), archive, 0o600)


def evaluate_archive(
    spec: TaskSpec,
    archive: bytes,
    *,
    submission_id: str,
    run_id: str,
    round_id: str,
    phase: str,
    out_dir: str,
    pristine: Optional[Pristine] = None,
    candidate_version: Optional[int] = None,
    submitted_at: Optional[float] = None,
) -> Dict[str, Any]:
    """Evaluate a submission already saved by the caller in out_dir."""
    if phase not in PHASES:
        raise ValueError("unsupported authoritative evaluation phase")
    if phase == "public":
        judge = spec.judge
        if not judge.public_eval_cmd:
            raise ValueError("task has no public evaluator")
        spec = replace(spec, judge=replace(
            judge, eval_cmd=judge.public_eval_cmd, eval_timeout=judge.public_eval_timeout,
            private_artifact_paths=(judge.public_private_artifact_path,), optional_private_artifact_paths=(),
        ))
    submitted_at = time.time() if submitted_at is None else submitted_at
    archive_sha256 = hashlib.sha256(archive).hexdigest()
    record: Dict[str, Any] = {
        "round_id": round_id,
        "phase": phase,
        "archive_sha256": archive_sha256,
        "archive_size": len(archive),
    }

    def stop_processes(when: str) -> None:
        left = stop_candidate_processes()
        if left:
            record[f"processes_alive_{when}"] = left[:50]
            raise RuntimeError(f"{len(left)} process(es) could not be stopped {when} the evaluation")

    def run() -> Dict[str, Any]:
        try:
            archive_files = archive_rules.validate_archive(archive)
        except ValueError as exc:
            record["archive_rejected"] = str(exc)
            return grading.infrastructure_report(
                spec.task_id, submission_id, f"Submission archive rejected: {exc}",
                status="archive_rejected",
            )
        allowed = archive_rules.filter_files(archive_files, spec.submit_paths, spec.submit_exclude)
        record["files_allowed"] = len(allowed)
        record["files_rejected"] = sorted(set(archive_files) - set(allowed))[:50]

        if pristine is not None:
            stop_processes("before")
            pristine.restore()
            if spec.judge.reset_cmd:
                subprocess.run(["/bin/bash", "-c", spec.judge.reset_cmd], check=True,
                               env=_eval_environment(), timeout=600)
        os.makedirs(spec.cwd, exist_ok=True)

        mode = gpu.check_mode()
        if spec.gpu.required and mode != "off":
            idle, gpus = gpu.wait_idle(spec.gpu.idle_memory_mib, spec.gpu.idle_wait_seconds)
            record["gpu_before"] = gpus
            record["gpu_idle"] = idle
            if not idle and mode == "enforce":
                return grading.infrastructure_report(
                    spec.task_id, submission_id,
                    "Evaluation GPU was not idle, so no measurement was taken "
                    f"({gpu.describe(gpus)}). Stop every GPU process in the work "
                    "container before submitting.",
                    status="gpu_not_idle",
                )

        context = build_context(
            spec, submission_id=submission_id, run_id=run_id, round_id=round_id,
            phase=phase, archive_sha256=archive_sha256, candidate_version=candidate_version,
        )
        if spec.judge.host_adapter:
            # Only tasks that require a fresh, host-inspected Judge use the
            # bounded Unix socket protocol. No Docker API in the sidecar.
            from .dispatch import remote_evaluation
            outcome = remote_evaluation(spec, context, archive, out_dir)
        else:
            _write_private(
                CONTEXT_PATH,
                (json.dumps(context, sort_keys=True, allow_nan=False) + "\n").encode(),
            )
            if allowed:
                _extract(spec, archive, allowed, out_dir)
            outcome = _run_eval(spec, out_dir, spec.judge.eval_timeout)
        record.update({
            "exit_code": outcome["exit_code"],
            "timed_out": outcome["timed_out"],
            "output_limit_exceeded": outcome["output_limit_exceeded"],
            "runtime_seconds": outcome["elapsed"],
        })
        stop_processes("after")
        if outcome["output_limit_exceeded"]:
            return grading.infrastructure_report(
                spec.task_id, submission_id, "Evaluation exceeded the output limit",
                status="output_limit_exceeded",
            )
        artifact_error = _collect_private_artifacts(spec, out_dir)
        if artifact_error:
            record["private_artifact_error"] = artifact_error
        report = grading.grade_structured(
            spec.task_id, submission_id, outcome["output"],
            timed_out=outcome["timed_out"], runtime_seconds=outcome["elapsed"],
        )
        if outcome["exit_code"] != 0 or outcome["timed_out"] or artifact_error:
            grading.mark_infrastructure_failure(report)
        if spec.judge.rescale and report.get("valid") is True:
            bounds = spec.judge.rescale
            value = 100.0 * (report["score"] - bounds["lower"]) / (bounds["upper"] - bounds["lower"])
            report["score_0_100"] = max(0.0, min(100.0, value))
        return report

    try:
        try:
            report = run()
        finally:
            try:
                os.unlink(CONTEXT_PATH)
            except OSError:
                pass
            # Nothing the evaluation started may outlive it: not candidate
            # code, and not a verifier process that was left hanging (it would
            # keep the GPU busy).  If something cannot be stopped the container
            # is no longer in a known state and the result is not reported.
            if "exit_code" not in record:
                stop_processes("after")
    except Exception as exc:  # the caller must always get a report
        if isinstance(exc, JudgeCleanupUnknown) and phase != "final":
            raise
        record["error"] = f"{type(exc).__name__}: {exc}"
        report = grading.infrastructure_report(
            spec.task_id, submission_id,
            "Evaluation infrastructure failed before grading completed",
        )
    report["submitted_at"] = submitted_at
    _write_json(os.path.join(out_dir, "report.json"), report)
    _write_json(os.path.join(out_dir, "evaluation.json"), record)
    return report
