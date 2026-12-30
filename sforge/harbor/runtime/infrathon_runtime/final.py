"""Separate verifier: score the final snapshot and write the Harbor reward.

Harbor starts a new container from the Judge image after the agent environment
is gone and puts the sidecar's exported run record back at
``/var/lib/infrathon/export``.  This entry point

1. evaluates the final snapshot on its own, as a ``final``-phase round --
   unless the integrity review, done by the reviewer sidecar before the agent
   environment was removed, stopped it (the snapshot then gets the same
   unscored report a rejected ``sforge-submit`` gets);
2. combines it with the recorded interactive rounds using the task's
   selection policy (the run result is the best valid score of all of them);
3. writes ``/logs/verifier/reward.json`` (numbers only, as Harbor requires)
   and ``/logs/verifier/infrathon_result.json`` (the full record).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import sys
import time
import uuid
from typing import Any, Dict, List, Optional

from . import grading
from .evaluate import _write_json, evaluate_archive, save_submission
from .reset import become_subreaper
from .spec import (EXPORT_DIR, FINAL_REVIEW_NAME, FINAL_SNAPSHOT_NAME, REVIEW_CONFIG_NAME,
                   STATE_DIR, TaskSpec, load_spec)

VERIFIER_DIR = "/logs/verifier"
FINAL_OUT_DIR = "/var/lib/infrathon/final"
# The reviewer's audit trail is a Harbor artifact too and is put back here.
REVIEW_AUDIT_DIR = "/var/lib/infrathon/review"


def _load_json(path: str) -> Optional[Dict[str, Any]]:
    try:
        with open(path, encoding="utf-8") as stream:
            data = json.load(stream)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _number(value: Any, default: float = 0.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    return float(value) if math.isfinite(value) else default


def collection_status(history: Optional[Dict[str, Any]], snapshot_available: bool) -> Dict[str, Any]:
    """Describe interrupted collection separately from the best valid score.

    Harbor can copy files from a stopped sidecar even when the drain hook
    failed. Never infer a score from a per-round file left by a dying Judge.
    """
    closed = _load_json(os.path.join(EXPORT_DIR, "closed.json")) or {}
    run_id = (history or {}).get("run_id")
    entries = (history or {}).get("entries", [])
    recorded = {e.get("round") for e in entries if isinstance(e, dict)}
    judge_closed = bool(run_id and closed.get("run_id") == run_id
                        and closed.get("rounds") == len(entries))
    try:
        with os.scandir(os.path.join(EXPORT_DIR, "rounds")) as rounds:
            unfinished = sorted(r.name for r in rounds if r.name not in recorded
                                and r.is_dir(follow_symlinks=False))
    except OSError:
        # A missing or unreadable evidence directory must not erase an
        # already committed score. An empty directory may be omitted by cp.
        unfinished = None if entries else []
    return {
        "complete": judge_closed and snapshot_available and unfinished == [],
        "judge_closed": judge_closed,
        "final_snapshot_available": snapshot_available,
        "unrecorded_rounds": unfinished,
    }


def final_review_decision(
    config: Optional[Dict[str, Any]], review: Optional[Dict[str, Any]],
    snapshot_sha256: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """The integrity review that applies to the final snapshot, if any.

    ``config`` is how the run was reviewed (``review.json`` in the record),
    ``review`` what the reviewer said about the final snapshot and
    ``snapshot_sha256`` the digest of the snapshot about to be evaluated.
    A run that reviews agent submissions and has no review of exactly these
    bytes (none recorded, an unusable record, a record about other bytes) has
    not reviewed its final snapshot: in ``enforce`` mode it is not evaluated.
    Returns None when the final snapshot is not subject to review.
    """
    if not config or config.get("mode") in (None, "off"):
        return None
    if "agent" not in (config.get("kinds") or ()):
        return None
    enforcing = config.get("mode") == "enforce"
    usable = isinstance(review, dict) and review.get("status") in (
        "pass", "violation", "flagged", "error", "skipped"
    ) and isinstance(review.get("blocking"), bool)
    reason = None
    if not usable:
        reason = (review or {}).get("reason") or "the final snapshot was not reviewed"
    elif snapshot_sha256 is not None and review.get("archive_sha256") != snapshot_sha256:
        reason = "the recorded review is not about the files of the final snapshot"
    if reason is not None:
        return {
            "review_id": (review or {}).get("review_id"),
            "mode": config.get("mode"),
            "status": "error",
            "blocking": enforcing,
            "reviewed": False,
            "reason": str(reason)[:500],
            "rules": [],
            "feedback_to_agent": None,
            "cache_hit": False,
        }
    return review


def build_result(
    spec: TaskSpec,
    history: Optional[Dict[str, Any]],
    final_report: Optional[Dict[str, Any]],
    final_note: Optional[str],
    submission_id: str,
    final_review: Optional[Dict[str, Any]] = None,
    review_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    interactive: List[Dict[str, Any]] = []
    if history:
        interactive = [e for e in history.get("entries", []) if isinstance(e, dict)]
    final_entry: Optional[Dict[str, Any]] = None
    if final_report is not None:
        final_entry = grading.history_entry(
            submission_id=submission_id, task_id=spec.task_id,
            round_id=spec.judge.final_round_id, report=final_report,
        )
    direction, policy = spec.judge.score_direction, spec.judge.selection
    best_interactive = grading.select_best(interactive, direction, policy)
    combined = interactive + ([final_entry] if final_entry else [])
    best = grading.select_best(combined, direction, policy)
    has_score = bool(best.get("best_valid")) and best.get("best_score") is not None
    return {
        "schema_version": 1,
        "task_id": spec.task_id,
        "run_id": (history or {}).get("run_id"),
        "score_direction": direction,
        "selection": policy,
        "valid": has_score,
        "score": best["best_score"] if has_score else None,
        "best_round": best["best_round"] if has_score else None,
        "best_is_final": has_score and best["best_round"] == spec.judge.final_round_id,
        "best_interactive": best_interactive,
        "final": {
            "round": spec.judge.final_round_id,
            "evaluated": final_report is not None and not (final_review or {}).get("blocking"),
            "note": final_note,
            "report": final_report,
            "integrity_review": final_review,
        },
        "integrity_review": review_config or {"mode": "off"},
        "history_available": history is not None,
        "interactive_entries": interactive,
    }


def reward_from_result(spec: TaskSpec, result: Dict[str, Any]) -> Dict[str, float]:
    final_report = result["final"]["report"] or {}
    interactive = result["interactive_entries"]
    best_interactive = result["best_interactive"]
    rewards = {
        "reward": _number(result["score"], spec.judge.invalid_reward)
        if result["valid"] else float(spec.judge.invalid_reward),
        "valid": 1.0 if result["valid"] else 0.0,
        "final_valid": 1.0 if final_report.get("valid") is True else 0.0,
        "final_score": _number(final_report.get("score")),
        "best_interactive_score": _number(best_interactive.get("best_score")),
        "interactive_submissions": float(len(interactive)),
        "interactive_valid_submissions": float(
            sum(1 for e in interactive if e.get("valid") is True and e.get("status") == "completed")
        ),
        "best_is_final": 1.0 if result["best_is_final"] else 0.0,
        # Submissions the integrity review ended without a score.
        "integrity_rejected_submissions": float(sum(
            1 for e in interactive
            if (e.get("integrity_review") or {}).get("status") == "violation"
            and (e.get("integrity_review") or {}).get("blocking") is True)),
        "final_integrity_rejected": 1.0 if (
            (result["final"].get("integrity_review") or {}).get("status") == "violation"
            and (result["final"].get("integrity_review") or {}).get("blocking") is True) else 0.0,
        # Reviews (submissions and final snapshot) that ended without a
        # verdict.  With ON_ERROR=admit such a submission was still evaluated.
        "integrity_review_errors": float(sum(
            1 for e in interactive + [result["final"]]
            if (e.get("integrity_review") or {}).get("status") == "error")),
    }
    if spec.judge.rescale:
        bounds = spec.judge.rescale
        scaled = 100.0 * (rewards["reward"] - bounds["lower"]) / (bounds["upper"] - bounds["lower"])
        rewards["score_0_100"] = max(0.0, min(100.0, scaled)) if result["valid"] else 0.0
    return rewards


def _lock_down_state() -> None:
    """Make the run record and the reward directory root-only before any
    candidate code runs.

    Harbor restores the exported record with the host user's ownership and
    permissive directory modes; candidate code runs here as an unprivileged
    account and must not be able to read earlier rounds or replace the
    final snapshot.
    """
    # The reward directory too: Harbor empties it and leaves it world-writable,
    # and the reward written there must not be replaceable by candidate code.
    for path in (STATE_DIR, EXPORT_DIR, VERIFIER_DIR, REVIEW_AUDIT_DIR):
        if os.path.isdir(path) and not os.path.islink(path):
            os.chown(path, 0, 0)
            os.chmod(path, 0o700)


def _remove_rewards() -> None:
    for name in ("reward.json", "reward.txt"):
        try:
            os.unlink(os.path.join(VERIFIER_DIR, name))
        except OSError:
            pass


def main(argv: Optional[List[str]] = None) -> int:
    """Write the run-level reward, or no reward at all.

    The task verifier writes its own ``reward.json``/``reward.txt`` (the final
    evaluation alone) into the directory Harbor reads the reward from.  If this
    entry point fails before replacing them, they are removed so Harbor reports
    a missing reward instead of silently recording the wrong number.
    """
    try:
        return _main()
    except BaseException:
        _remove_rewards()
        raise


def _main() -> int:
    spec = load_spec()
    os.makedirs(VERIFIER_DIR, exist_ok=True)
    _lock_down_state()
    if not become_subreaper():
        raise RuntimeError("cannot track orphaned final verifier processes")
    history = _load_json(os.path.join(EXPORT_DIR, "history.json"))
    review_config = _load_json(os.path.join(EXPORT_DIR, REVIEW_CONFIG_NAME))
    snapshot_info = _load_json(os.path.join(EXPORT_DIR, "final_snapshot.json")) or {}
    run_id = (history or {}).get("run_id") or "harbor-" + uuid.uuid4().hex[:16]
    submission_id = uuid.uuid4().hex

    final_report: Optional[Dict[str, Any]] = None
    final_note: Optional[str] = None
    final_review: Optional[Dict[str, Any]] = None
    snapshot_path = os.path.join(EXPORT_DIR, FINAL_SNAPSHOT_NAME)
    has_snapshot = os.path.isfile(snapshot_path) and not os.path.islink(snapshot_path)
    if has_snapshot:
        with open(snapshot_path, "rb") as stream:
            archive = stream.read()
        final_note = f"final snapshot source: {snapshot_info.get('source', 'unknown')}"
        final_review = final_review_decision(
            review_config, _load_json(os.path.join(EXPORT_DIR, FINAL_REVIEW_NAME)),
            hashlib.sha256(archive).hexdigest())
        if final_review is not None:
            print(f"[infrathon] integrity review of the final snapshot: "
                  f"{final_review.get('status')} (blocking={final_review.get('blocking')})",
                  flush=True)
        if final_review is not None and final_review.get("blocking"):
            # As for a rejected sforge-submit: not benchmarked, no score.
            final_note += "; stopped by the integrity review, not evaluated"
            final_report = grading.integrity_report(spec.task_id, submission_id, final_review)
            final_report["submitted_at"] = time.time()
        else:
            print(f"[infrathon] evaluating final snapshot ({len(archive)} bytes) as "
                  f"{spec.judge.final_round_id}", flush=True)
            save_submission(FINAL_OUT_DIR, archive)
            final_report = evaluate_archive(
                spec, archive, submission_id=submission_id, run_id=run_id,
                round_id=spec.judge.final_round_id, phase="final",
                out_dir=FINAL_OUT_DIR, pristine=None, submitted_at=time.time(),
            )
    else:
        final_note = snapshot_info.get("reason") or "no final snapshot was captured"
        print(f"[infrathon] {final_note}", flush=True)

    result = build_result(spec, history, final_report, final_note, submission_id,
                          final_review=final_review, review_config=review_config)
    result["collection"] = collection_status(history, has_snapshot)
    if not result["collection"]["complete"]:
        print("[infrathon] incomplete collection: " + json.dumps(result["collection"]), flush=True)
    reward = reward_from_result(spec, result)

    # Evidence first (best effort), the reward last.
    try:
        private_dir = os.path.join(FINAL_OUT_DIR, "private")
        if os.path.isdir(private_dir):
            shutil.copytree(private_dir, os.path.join(VERIFIER_DIR, "final_private"),
                            dirs_exist_ok=True)
        for name in ("test_output.txt", "evaluation.json"):
            source = os.path.join(FINAL_OUT_DIR, name)
            if os.path.isfile(source):
                shutil.copyfile(source, os.path.join(VERIFIER_DIR, "final_" + name))
    except OSError as exc:
        print(f"[infrathon] could not copy final evidence: {exc}", flush=True)

    # The task verifier wrote its own reward files (the final evaluation
    # alone) into this directory; replace them with the run-level result.
    _remove_rewards()
    _write_json(os.path.join(VERIFIER_DIR, "infrathon_result.json"), result)
    _write_json(os.path.join(VERIFIER_DIR, "reward.json"), reward)
    for name in ("infrathon_result.json", "reward.json"):
        os.chmod(os.path.join(VERIFIER_DIR, name), 0o644)
    print("[infrathon] reward: " + json.dumps(reward, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
