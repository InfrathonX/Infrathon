#!/usr/bin/env python3
"""Check one completed Infrathon reference run with the default single submission."""

import argparse
import json
import math
import os
from pathlib import Path
from runpy import run_path

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
from harbor.publisher.packager import Packager

TASK = Path(__file__).resolve().parents[1]
# Import only the helper next to this checker, even when inspecting an
# unrelated download with --task. Never import Python from the job directory.
check_interactive = run_path(str(Path(__file__).resolve().with_name("check_interactive_report.py")))["check"]


def read(path):
    return json.loads(path.read_bytes())


def find_trial(path):
    if (path / "verifier").is_dir():
        return path
    trials = [p.parent for p in path.glob("*/result.json")]
    if len(trials) != 1:
        raise ValueError("Choose a completed single-trial job or its trial directory")
    return trials[0]


def check(path, task=TASK):
    trial = find_trial(path)
    result = read(trial / "result.json")
    if result["agent_info"]["name"] != "oracle":
        raise ValueError("This check is for the reference Oracle only")
    # Harbor may correctly award the initial workspace a final score even
    # when the Oracle script could not start. A score alone is insufficient.
    if result["exception_info"] is not None:
        kind = result["exception_info"].get("exception_type", "unknown exception")
        raise ValueError(f"Oracle trial failed ({kind}). Check trial.log and agent/oracle.txt")
    if result["reward_valid"] is not True or result["verifier_environment_mode"] != "separate":
        raise ValueError("Missing valid reward from a separate verifier")
    digest = read(trial / "lock.json")["task"]["digest"]
    if digest != "sha256:" + Packager.compute_content_hash(task)[0]:
        raise ValueError("The trial used a different task. Pass the matching directory with --task")

    verifier = trial / "verifier"
    report = read(verifier / "infrathon_result.json")
    reward = read(verifier / "reward.json")
    spec = read(task / "tests/infrathon.json")
    if report["task_id"] != spec["task_id"]:
        raise ValueError("The verifier reported a different task ID")
    if (report["final"]["report"] or {}).get("timed_out"):
        raise ValueError("The independent final evaluation timed out")
    if reward != result["verifier_result"]["rewards"] or reward["valid"] != 1:
        raise ValueError("Invalid reward or mismatch between Harbor and the verifier")
    if report["collection"]["complete"] is not True or report["valid"] is not True:
        raise ValueError("Trial collection or scoring is incomplete")
    entries = report["interactive_entries"]
    if (len(entries) != 1 or entries[0]["status"] != "completed"
            or entries[0]["valid"] is not True or reward["interactive_submissions"] != 1
            or reward["interactive_valid_submissions"] != 1):
        raise ValueError("Expected one valid interactive Oracle submission")
    final = report["final"]
    if (final["evaluated"] is not True or not final["report"]
            or final["report"]["valid"] is not True or reward["final_valid"] != 1):
        raise ValueError("Expected a valid independent final evaluation")
    if reward["integrity_review_errors"] != 0:
        raise ValueError("Integrity review failed")
    if any(phase["task_id"] != spec["task_id"] for phase in (entries[0], final["report"])):
        raise ValueError("The measurements belong to a different task ID")
    # SForge may legitimately score a failed submission as valid with
    # reward 0. The reference check also needs to catch failed probes.
    for name, phase in (("interactive", entries[0]), ("final", final["report"])):
        if phase.get("timed_out", False) is not False:
            raise ValueError(f"Oracle {name} evaluation timed out")
        metrics = phase.get("metrics", {})
        if not isinstance(metrics, dict) or metrics.get("correctness_gate_passed", True) is not True:
            raise ValueError(f"Oracle {name} failed its correctness gate")
        passed, total = phase.get("passed", 0), phase.get("total_tests", 0)
        if type(total) is not int or type(passed) is not int or not 0 <= passed <= total:
            raise ValueError(f"Oracle {name} evaluation: invalid test counts")
        if total and not passed:
            raise ValueError(f"Oracle {name} evaluation: no tests passed")
    check_interactive(trial)
    interactive, last = entries[0]["score"], final["report"]["score"]
    judge = spec["judge"]
    direction = judge["score_direction"]
    if direction not in {"maximize", "minimize"}:
        raise ValueError("Unknown score direction")
    if not all(type(s) in (int, float) and math.isfinite(s) for s in (interactive, last)):
        raise ValueError("Expected two finite measurements")
    best = (min if direction == "minimize" else max)(interactive, last)
    if (reward["best_interactive_score"] != interactive or reward["final_score"] != last
            or best != report["score"] or best != reward["reward"]):
        raise ValueError("Score mismatch between measurements, report and reward")
    summary = {"interactive": interactive, "final": last, "reward": best, "task": digest, "direction": direction}
    if best == 0:
        summary["note"] = "Valid, but a score of 0 means that both evaluations missed the task's quality gate."
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="Harbor job or trial directory")
    parser.add_argument("--task", type=Path, default=TASK, help="Matching local task directory")
    args = parser.parse_args()
    try:
        summary = check(args.path, args.task)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, IndexError, OverflowError) as exc:
        parser.exit(1, f"Oracle check failed: {exc}\n")
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
