"""Cross-check the raw first-round report before running the task's Oracle checker."""

import json
from pathlib import Path
import sys


def check(path):
    root = Path(path)
    if not (root / "verifier").is_dir():
        trials = [p.parent for p in root.glob("*/result.json")]
        if len(trials) != 1:
            raise ValueError("Choose a single completed trial or its job")
        root, = trials
    summary = json.loads((root / "verifier/infrathon_result.json").read_bytes())
    if len(summary["interactive_entries"]) != 1:
        raise ValueError("Expected one interactive round")
    entry, = summary["interactive_entries"]
    if entry.get("round") != "agent-1" or entry.get("status") != "completed":
        raise ValueError("Expected a single completed Oracle submission")
    # Older packages omitted the correctness gate and timeout from history.
    file = root / "artifacts/var/lib/infrathon/export/rounds/agent-1/report.json"
    if not file.resolve().is_relative_to(root.resolve()) or not file.is_file():
        raise ValueError("Missing original agent-1/report.json in the trial artifacts")
    report = json.loads(file.read_bytes())
    if not report["submission_id"] or report["task_id"] != summary["task_id"]:
        raise ValueError("Unexpected interactive report identity")
    for key in ("submission_id", "task_id", "valid", "score", "passed", "total_tests"):
        if report[key] != entry[key]:
            raise ValueError(f"Interactive report disagrees with history on {key}")
    if report["timed_out"] is not False or report["valid"] is not True:
        raise ValueError("Interactive evaluation timed out or was invalid")
    metrics = report.get("metrics", {})
    if not isinstance(metrics, dict) or metrics.get("correctness_gate_passed", True) is not True:
        raise ValueError("Interactive evaluation failed its correctness gate")
    history_metrics = entry.get("metrics", {})
    if entry.get("timed_out", False) is not False or not isinstance(history_metrics, dict):
        raise ValueError("Unexpected interactive history flags")
    if ("correctness_gate_passed" in history_metrics and
            (history_metrics["correctness_gate_passed"] is not True or
             metrics.get("correctness_gate_passed") is not True)):
        raise ValueError("Interactive history disagrees with the correctness gate")
    passed, total = report["passed"], report["total_tests"]
    if type(total) is not int or type(passed) is not int or not 0 <= passed <= total or (total and not passed):
        raise ValueError("Invalid interactive test counts")
    return report


if __name__ == "__main__":
    try:
        check(sys.argv[1])
    except (OSError, ValueError, TypeError, KeyError, AttributeError, IndexError) as exc:
        sys.exit(f"Interactive check failed: {exc}")
    print("Original interactive report checked.")
