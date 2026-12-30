#!/usr/bin/env python3
"""sforge-submit: submit the current work files to the Judge for evaluation.

Self-contained (standard library only, no package imports) because it is
installed as a single file in the Work image.  The command name, options and
output layout follow the SForge tool so task instructions stay valid.

The Judge sidecar has no network.  A submission is a ``tar.gz`` written to the
inbox volume; the result is read from the outbox volume.
"""

import json
import math
import os
import resource
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import uuid

CONFIG_PATH = os.environ.get("INFRATHON_CLIENT_CONFIG", "/opt/infrathon/client.json")
FINAL_SNAPSHOT_NAME = "final_submission.tar.gz"
MAX_BYTES = 128 * 1024 * 1024  # archive.MAX_BYTES, enforced while tar writes
REGISTER = "/run/infrathon/submit.sock"
BAR = "=" * 40

USAGE = """Usage: sforge-submit [OPTIONS]

Submit current code to the judge for evaluation.
Results include score, pass rate, and a summary of findings.

Options:
  --list, -l      List manual submissions and scores
  --details, -d   Submit and show detailed per-test results (triggers a new submission)
  -h, --help      Show this help message"""


def fail(message, code=1):
    print("ERROR: " + message, file=sys.stderr)
    sys.exit(code)


def load_config():
    try:
        with open(CONFIG_PATH, encoding="utf-8") as stream:
            config = json.load(stream)
    except (OSError, ValueError) as exc:
        fail("cannot read %s: %s" % (CONFIG_PATH, exc))
    config.setdefault("inbox", "/infrathon/inbox")
    config.setdefault("outbox", "/infrathon/outbox")
    if os.environ.get("SFORGE_PATCH_DIR"):
        config["cwd"] = os.environ["SFORGE_PATCH_DIR"]
    return config


def read_json(path):
    try:
        with open(path, encoding="utf-8") as stream:
            data = json.load(stream)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def number_text(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, float) and value == int(value) and abs(value) < 1e15:
        return str(int(value))
    return json.dumps(value)


def percent_text(rate):
    try:
        return number_text(math.floor(float(rate) * 1000) / 10) + "%"
    except (TypeError, ValueError):
        return "-"


def value_text(value):
    return value if isinstance(value, str) else json.dumps(value, separators=(",", ":"))


def build_archive(config, destination):
    """Pack the submit paths, limiting both the archive and tar diagnostics."""
    cwd = config["cwd"]
    existing = [path for path in config.get("submit_paths", []) if os.path.exists(os.path.join(cwd, path))]
    if not config.get("submit_paths"):
        existing = ["."]
    if not existing:
        command = ["tar", "czf", "-", "--files-from", "/dev/null"]
    else:
        command = [
            "tar", "czf", "-",
            "--transform=s,^\\.$,__sforge_archive_root__,",
            "--transform=s,^\\./,,",
            "--exclude=.git",
        ]
        # tar never matches a pattern that ends with a slash ("build/"), so the
        # slash is dropped; the Judge applies the same exclusion list again.
        command += ["--exclude=" + (pattern.rstrip("/") or pattern)
                    for pattern in config.get("submit_exclude", [])]
        command += ["--", *existing]

    def bound_files():
        soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
        limit = min(value for value in (MAX_BYTES + 1, soft, hard) if value >= 0)
        resource.setrlimit(resource.RLIMIT_FSIZE, (limit, limit))

    with open(destination, "xb") as output:
        try:
            with tempfile.TemporaryFile() as errors:
                result = subprocess.run(command, cwd=cwd, stdout=output, stderr=errors,
                                        preexec_fn=bound_files, timeout=180)
                size = os.fstat(output.fileno()).st_size
                if size > MAX_BYTES:
                    fail("submission exceeds the compressed size limit")
                if result.returncode != 0:
                    errors.seek(0)
                    fail("cannot pack submission: " + errors.read(4096).decode("utf-8", "replace").strip())
                return size
        except BaseException:
            os.unlink(destination)
            raise


def run_pre_submit_hook(config):
    hook = os.environ.get("SFORGE_PRE_SUBMIT_HOOK") or config.get("pre_submit_hook")
    if not hook:
        return
    if not hook.startswith("/"):
        fail("pre-submit hook must be an absolute path", 64)
    if os.path.islink(hook) or not os.path.isfile(hook) or not os.access(hook, os.X_OK):
        fail("pre-submit hook must be a regular, non-symlink executable", 64)
    real_hook, real_cwd = os.path.realpath(hook), os.path.realpath(config["cwd"])
    if not real_hook.startswith(real_cwd + os.sep):
        fail("pre-submit hook must resolve inside the work directory", 64)
    print("Running pre-submit cleanup hook...", file=sys.stderr)
    status = subprocess.run([real_hook], cwd=config["cwd"]).returncode
    if status != 0:
        print("ERROR: pre-submit cleanup hook failed (exit %d); submission cancelled" % status,
              file=sys.stderr)
        sys.exit(status)


def list_history(config):
    history = read_json(os.path.join(config["outbox"], "history.json"))
    if history is None:
        fail("No response from judge server")
    entries = [e for e in history.get("entries", []) if e.get("type") == "submission"]
    print("")
    print(BAR)
    print("  Manual Submission History")
    print("  Total manual submissions: %d" % len(history.get("entries", [])))
    print("  Best manual pass rate: " + percent_text(history.get("best_pass_rate") or 0))
    if history.get("best_score") is not None:
        print("  Best manual score: " + number_text(history["best_score"]))
    print(BAR)
    print("")
    if entries:
        row = "  %-14s %-10s %-8s %-12s %-10s %s"
        print(row % ("ROUND", "STATUS", "VALID", "PASS_RATE", "SCORE", "SUMMARY"))
        print(row % ("-----", "------", "-----", "---------", "-----", "-------"))
        for entry in entries:
            summary = entry.get("summary") or "-"
            if len(summary) > 40:
                summary = summary[:37] + "..."
            print(row % (
                entry.get("round") or "-",
                entry.get("status") or "-",
                {True: "yes", False: "no"}.get(entry.get("valid"), "-"),
                percent_text(entry["pass_rate"]) if entry.get("pass_rate") is not None else "-",
                number_text(entry["score"]) if entry.get("score") is not None else "-",
                summary,
            ))
    print("")


def guard_request(path, request, expected):
    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as conn:
        conn.settimeout(150)
        try:
            conn.connect(path)
            conn.sendall(request.encode("ascii"))
            if conn.recv(64) != expected:
                fail("Work guard refused the handoff")
        except OSError as exc:
            fail("Work guard is unavailable: %s" % exc)


def final_snapshot(config, paused=False):
    """Record the final work files (run by Harbor when the session ends)."""
    if os.geteuid() != 0:
        fail("only the Work controller or Harbor can collect a snapshot")
    private = os.path.join(config["inbox"], ".work-guard")
    if not paused:
        guard_request(os.path.join(private, "control.sock"), "seal", b"sealed")
    target = (os.path.join(private, "paused.tar.gz") if paused else
              os.path.join(config["inbox"], FINAL_SNAPSHOT_NAME))
    partial = os.path.join(private, ".final-%s.partial" % uuid.uuid4().hex)
    size = build_archive(config, partial)
    if os.path.isdir(target) and not os.path.islink(target):
        shutil.rmtree(target, ignore_errors=True)
    os.chmod(partial, 0o600)
    os.replace(partial, target)
    print("final snapshot recorded: %d bytes" % size)


def wait_for(path, predicate, timeout, interval):
    deadline = time.monotonic() + timeout
    while True:
        data = read_json(path)
        if data is not None and predicate(data):
            return data
        if time.monotonic() >= deadline:
            return data
        time.sleep(interval)


def print_report(config, round_id, report, history_before, history_after, details_mode):
    metrics = report.get("metrics") if isinstance(report.get("metrics"), dict) else {}
    score = report.get("score")
    valid = report.get("valid", True)
    print(BAR)
    print("  %s Results" % (round_id or "submission"))
    print(BAR)
    name = metrics.get("primary_score_name")
    if name:
        unit = metrics.get("primary_score_unit")
        current = metrics.get("primary_score_value", score)
        direction = metrics.get("primary_score_direction", "maximize")
        print("")
        print("  PRIMARY LEADERBOARD OBJECTIVE")
        print("  -----------------------------")
        print("  Metric:      " + str(name))
        print("  Current:     " + number_text(current) + (" " + str(unit) if unit else ""))
        best_round, best_score = history_after.get("best_round"), history_after.get("best_score")
        if best_round and best_score is not None:
            print("  Best manual: %s  (round %s)" % (number_text(best_score), best_round))
        if valid is True and score is not None:
            previous = history_before.get("best_score")
            if previous is None:
                print("  Manual delta: first valid manual score")
            else:
                delta = score - previous
                if direction == "minimize":
                    delta = -delta
                previous_round = history_before.get("best_round")
                print("  Manual delta: %s vs previous manual best %s%s" % (
                    number_text(delta), number_text(previous),
                    " (round %s)" % previous_round if previous_round else ""))
        if metrics.get("primary_score_formula"):
            print("  Formula:     " + str(metrics["primary_score_formula"]))
        print("  Note:        Secondary diagnostics below do not replace the primary score.")
        print("")
    if valid is False:
        print("  Valid:       no")
    if metrics.get("evaluation_status") == "integrity_rejected":
        review = metrics.get("integrity_review") or {}
        print("")
        print("  INTEGRITY REVIEW: REJECTED (not benchmarked, no score)")
        print("  ------------------------------------------------------")
        for rule in review.get("rules") or []:
            print("  Rule:        " + str(rule))
        if review.get("feedback"):
            print("  Feedback:    " + str(review["feedback"]))
        print("")
    if score is not None:
        print("  Score:       " + number_text(score))
    total = report.get("total_tests") or 0
    if total > 0:
        print("  Pass rate:   " + percent_text(report.get("pass_rate") or 0))
        print("  Passed:      %s/%s" % (report.get("passed"), total))
    if report.get("summary"):
        print("")
        print("  Summary:")
        print("    " + str(report["summary"]))
    if metrics:
        print("")
        print("  Metrics:")
        for key, value in metrics.items():
            print("    %s: %s" % (key, value_text(value)))
    print("")
    details = [d for d in report.get("details") or [] if isinstance(d, dict)]
    failures = [d for d in details if d.get("status") != "PASSED"]
    if failures:
        print("  Failed checks:")
        for detail in failures[:20]:
            print("    - " + str(detail.get("name")))
        if len(failures) > 20:
            print("    ... and %d more" % (len(failures) - 20))
    elif total > 0:
        print("  All tests passed!")
    if details_mode and details:
        print("")
        print("  Details:")
        for detail in details:
            message = detail.get("message")
            print("    [%s] %s%s" % (detail.get("status"), detail.get("name"),
                                     ": " + str(message) if message else ""))
    print(BAR)
    print("")


def submit(config, details_mode):
    inbox, outbox = config["inbox"], config["outbox"]
    ready = read_json(os.path.join(outbox, "ready"))
    if ready is None:
        fail("the judge is not ready (no %s/ready)" % outbox)
    if ready.get("drain_before_submit") or os.environ.get("SFORGE_PRE_SUBMIT_HOOK"):
        run_pre_submit_hook(config)

    submission_id = uuid.uuid4().hex
    partial = os.path.join(inbox, ".%s.partial" % submission_id)
    size = build_archive(config, partial)
    print("")
    print(BAR)
    print("  Submitting for evaluation")
    print("  Archive size: %d bytes" % size)
    print("  Waiting for test results...")
    print(BAR)
    print("")
    sys.stdout.flush()

    history_before = read_json(os.path.join(outbox, "history.json")) or {}
    os.chmod(partial, 0o644)
    request = os.path.join(inbox, "req-%s.tar.gz" % submission_id)
    try:
        guard_request(REGISTER, submission_id, b"registered")
        os.replace(partial, request)
    finally:
        if os.path.exists(partial):
            os.unlink(partial)
    result_path = os.path.join(outbox, "results", submission_id + ".json")

    def cleanup():
        try:
            os.unlink(request)
        except OSError:
            pass

    admission = wait_for(result_path, lambda data: True, 120, 0.5)
    if admission is None:
        cleanup()
        fail("Failed to submit to judge server (no response)")
    if admission.get("status") == "rejected":
        cleanup()
        detail = str(admission.get("detail") or "")
        code = admission.get("http_status")
        if code == 429 and ("budget" in detail.lower() or "exhausted" in detail.lower()):
            print("SUBMISSION LIMIT REACHED: " + detail, file=sys.stderr)
        elif code == 429:
            print("COOLDOWN: " + detail, file=sys.stderr)
        else:
            print("ERROR: Failed to submit to judge server (HTTP %s)" % code, file=sys.stderr)
        print(detail)
        sys.exit(1)

    round_id = admission.get("round_id") or ""
    remaining = admission.get("remaining_submissions")
    if round_id:
        if remaining is not None:
            print("  Round: %s  (remaining submissions: %s)" % (round_id, remaining))
        else:
            print("  Round: " + round_id)
        print("")
        sys.stdout.flush()

    max_wait = float(os.environ.get("SFORGE_SUBMIT_MAX_WAIT_SECONDS")
                     or config.get("max_wait_seconds") or 7200)
    review = ready.get("integrity_review") or {}
    if (not os.environ.get("SFORGE_SUBMIT_MAX_WAIT_SECONDS")
            and review.get("review_timeout_seconds") and ready.get("eval_timeout")):
        # A submission may spend the whole review time before its evaluation starts.
        max_wait = max(max_wait, float(ready["eval_timeout"])
                       + float(review["review_timeout_seconds"]) + 900)
    result = wait_for(result_path, lambda data: data.get("status") in ("completed", "error"),
                      max_wait, 2.0)
    cleanup()
    if result is None or result.get("status") not in ("completed", "error"):
        fail("Evaluation timed out or judge unreachable")

    history_after = read_json(os.path.join(outbox, "history.json")) or {}
    if result.get("error") or not isinstance(result.get("report"), dict):
        print(BAR)
        print("  %s: ERROR" % (round_id or "submission"))
        print("  " + str(result.get("error") or "no report"))
        if history_after.get("best_score") is not None:
            print("  Best manual score retained: %s (round %s)" % (
                number_text(history_after["best_score"]), history_after.get("best_round")))
        print("  No score for this round. Check previous rounds with sforge-submit --list.")
        print(BAR)
        sys.exit(1)
    print_report(config, round_id, result["report"], history_before, history_after, details_mode)


def main(argv):
    list_mode = details_mode = snapshot_mode = False
    for argument in argv:
        if argument in ("--list", "-l"):
            list_mode = True
        elif argument in ("--details", "-d"):
            details_mode = True
        elif argument in ("--final-snapshot", "--paused-snapshot"):
            snapshot_mode = argument
        elif argument in ("-h", "--help"):
            print(USAGE)
            return 0
        else:
            print("ERROR: Unknown option: " + argument, file=sys.stderr)
            print("Run 'sforge-submit --help' for usage.", file=sys.stderr)
            return 1
    config = load_config()
    if snapshot_mode:
        final_snapshot(config, paused=snapshot_mode == "--paused-snapshot")
    elif list_mode:
        list_history(config)
    else:
        submit(config, details_mode)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
