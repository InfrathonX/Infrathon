"""Sidecar collect hook: close admission and export the run record.

Harbor runs this in the Judge sidecar after the agent phase and after the Work
container has stopped.  It waits for an evaluation that is still running (an
accepted submission always gets its score, as with SForge), then stores the
final snapshot next to the history so one artifact carries the whole record.

The final snapshot is evaluated later, in a container that cannot reach the
reviewer.  Its integrity review therefore happens here, while the reviewer
sidecar is still running, and the decision travels with the record.  A
snapshot identical to an already reviewed submission is answered from the
reviewer's cache.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from typing import Any, Dict, List, Optional

from .review_gate import ReviewGate, ReviewUnavailable
from .server import _atomic_write, read_request
from .spec import (CONTROL_DIR, EXPORT_DIR, FINAL_REVIEW_NAME, FINAL_SNAPSHOT_NAME, INBOX_DIR,
                   load_spec)


def _store_final(data: bytes, source: str) -> Dict[str, Any]:
    target = os.path.join(EXPORT_DIR, FINAL_SNAPSHOT_NAME)
    temporary = target + ".tmp"
    with open(os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "wb") as stream:
        stream.write(data)
    os.replace(temporary, target)
    return {"source": source, "sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}


def _review_final(data: bytes) -> Optional[Dict[str, Any]]:
    """Integrity review of the final snapshot, or None when it is not reviewed."""
    try:
        gate = ReviewGate.connect(timeout=30.0)
    except ReviewUnavailable as exc:
        # The reviewer was there when the run started and is gone now.  The
        # record has no decision, so the final evaluation treats the snapshot
        # as not reviewed.
        return {"status": "error", "blocking": None, "reason": str(exc)[:500]}
    if gate is None:
        return None
    spec = load_spec()
    return gate.review(spec, data, round_id=spec.judge.final_round_id, kind="agent",
                       log=lambda message: print(message, file=sys.stderr, flush=True))


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="infrathon drain")
    parser.add_argument("--timeout", type=float, default=7200.0,
                        help="seconds to wait for a running evaluation")
    args = parser.parse_args(argv)

    os.makedirs(CONTROL_DIR, mode=0o700, exist_ok=True)
    os.makedirs(EXPORT_DIR, mode=0o700, exist_ok=True)
    with open(os.path.join(CONTROL_DIR, "close"), "w", encoding="utf-8") as stream:
        stream.write(str(time.time()))

    closed_path = os.path.join(EXPORT_DIR, "closed.json")
    deadline = time.monotonic() + args.timeout
    while not os.path.exists(closed_path) and time.monotonic() < deadline:
        time.sleep(1.0)
    closed: Dict[str, Any] = {}
    acknowledged = os.path.exists(closed_path)
    if acknowledged:
        with open(closed_path, encoding="utf-8") as stream:
            closed = json.load(stream)

    snapshot: Dict[str, Any]
    data: Optional[bytes] = None
    try:
        # The collect hook runs as root in the Work container; a file with any
        # other owner was put there by the agent and is not a snapshot.
        data = read_request(os.path.join(INBOX_DIR, FINAL_SNAPSHOT_NAME), owner_uid=0)
        snapshot = _store_final(data, "work-collect-hook")
    except ValueError as exc:
        paused_round = closed.get("inflight_round") if closed.get("work_paused_at_close") else None
        snapshot = {"source": None, "reason": f"no final snapshot was captured: {exc}"}
        if paused_round and closed.get("paused_snapshot_sha256"):
            # Files can change between submission and the end of review.
            # Only use the root-owned snapshot taken at the actual handoff.
            try:
                backup = read_request(os.path.join(INBOX_DIR, ".work-guard", "paused.tar.gz"),
                                      owner_uid=0)
                if hashlib.sha256(backup).hexdigest() != closed["paused_snapshot_sha256"]:
                    raise ValueError("paused snapshot digest mismatch")
                data = backup
                snapshot = _store_final(data, f"work-handoff:{paused_round}")
            except ValueError as backup_error:
                snapshot["reason"] = str(backup_error)
    _atomic_write(os.path.join(EXPORT_DIR, "final_snapshot.json"), snapshot, 0o600)

    review: Optional[Dict[str, Any]] = None
    if data is not None:
        review = _review_final(data)
        if review is not None:
            _atomic_write(os.path.join(EXPORT_DIR, FINAL_REVIEW_NAME), review, 0o600)

    print(json.dumps({"acknowledged": acknowledged, "closed": closed, "final_snapshot": snapshot,
                      "final_review": {key: review.get(key) for key in
                                       ("status", "blocking", "cache_hit")} if review else None},
                     indent=2, sort_keys=True))
    return 0 if acknowledged else 1


if __name__ == "__main__":
    sys.exit(main())
