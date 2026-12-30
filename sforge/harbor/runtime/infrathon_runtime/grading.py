"""Structured-result parsing, report construction and best-score selection.

Ported from ``sforge/harness/{grading,selection}.py`` and
``log_parsers/structured_json.py``.
"""

from __future__ import annotations

import json
import math
import re
from typing import Any, Dict, List, Optional

START_TEST_OUTPUT = ">>>>> Start Test Output"
END_TEST_OUTPUT = ">>>>> End Test Output"
START_RESULT = ">>>>> Start Structured Result"
END_RESULT = ">>>>> End Structured Result"
SUMMARY_MAX_LEN = 4096


def extract_test_output(raw_output: str) -> str:
    start_tok = "\n" + START_TEST_OUTPUT
    end_tok = "\n" + END_TEST_OUTPUT
    found_start = False
    start_idx = raw_output.find(start_tok)
    if start_idx != -1:
        start_idx += 1
        found_start = True
    elif raw_output.startswith(START_TEST_OUTPUT):
        start_idx = 0
        found_start = True
    end_idx = raw_output.rfind(end_tok)
    if found_start and end_idx != -1 and end_idx > start_idx:
        return raw_output[start_idx + len(START_TEST_OUTPUT):end_idx].strip()
    return raw_output


def _find_json_end(text: str) -> int:
    depth = 0
    in_string = False
    escape = False
    for index, char in enumerate(text):
        if escape:
            escape = False
            continue
        if char == "\\" and in_string:
            escape = True
            continue
        if char == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return index + 1
    raise ValueError("unterminated JSON object")


def _looks_like_result(obj: Dict[str, Any]) -> bool:
    return any(key in obj for key in ("score", "valid", "summary", "details"))


def strict_structured_result(output: str) -> Dict[str, Any]:
    """Serving's single authoritative result, with duplicate and non-finite keys refused."""
    if output.count(START_RESULT) != 1 or output.count(END_RESULT) != 1:
        raise ValueError("expected exactly one structured result marker pair")
    start = output.index(START_RESULT) + len(START_RESULT)
    end = output.index(END_RESULT)
    if end <= start:
        raise ValueError("structured result markers are out of order")

    def unique(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError("duplicate structured result key")
            obj[key] = value
        return obj

    def reject(value):
        raise ValueError("non-finite JSON constant")

    def finite(value):
        number = float(value)
        return number if math.isfinite(number) else reject(value)

    obj = json.loads(output[start:end], parse_constant=reject, parse_float=finite,
                     object_pairs_hook=unique)
    if not isinstance(obj, dict):
        raise ValueError("expected a structured result object")
    return obj


def parse_structured_json(output: str) -> Dict[str, Any]:
    start = output.find(START_RESULT)
    end = output.find(END_RESULT)
    if start != -1 and end != -1:
        block = output[start + len(START_RESULT):end].strip()
        try:
            parsed = json.loads(block)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    for match in re.finditer(r"^\s*\{", output, re.MULTILINE):
        try:
            candidate = output[match.start():]
            obj = json.loads(candidate[:_find_json_end(candidate)])
            if isinstance(obj, dict) and _looks_like_result(obj):
                return obj
        except (json.JSONDecodeError, ValueError):
            continue
    try:
        obj = json.loads(output.strip())
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    return {}


def _extract_score(test_output: str) -> Optional[float]:
    match = re.search(r"TOTAL_SCORE\s+(inf|\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)", test_output)
    return float(match.group(1)) if match else None


def _finite_number(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def grade_structured(
    task_id: str,
    submission_id: str,
    raw_output: str,
    *,
    timed_out: bool,
    runtime_seconds: float,
) -> Dict[str, Any]:
    """Build the report dictionary SForge calls ``EvalReport.to_dict()``."""
    test_output = extract_test_output(raw_output)
    data = parse_structured_json(test_output)
    raw_details = data.get("details") or []
    if not isinstance(raw_details, list):
        raw_details = []
    raw_details = [d for d in raw_details if isinstance(d, dict)]
    details = [
        {
            "name": d.get("name", ""),
            "status": d.get("status", ""),
            "message": d.get("message"),
            "score": d.get("score"),
            "weight": d.get("weight"),
        }
        for d in raw_details
    ]
    if raw_details:
        passed = sum(1 for d in raw_details if d.get("status") == "PASSED")
        failed = sum(1 for d in raw_details if d.get("status") == "FAILED")
        errors = sum(1 for d in raw_details if d.get("status") == "ERROR")
        total = len(raw_details)
    else:
        passed = int(data.get("passed", 0) or 0)
        failed = int(data.get("failed", 0) or 0)
        errors = int(data.get("errors", 0) or 0)
        total = int(data.get("total_tests", 0) or 0)
    pass_rate = data.get("pass_rate")
    if pass_rate is None:
        pass_rate = passed / total if total > 0 else 0.0
    score = data.get("score")
    if score is None:
        score = _extract_score(test_output)
    raw_valid = data.get("valid")
    valid = isinstance(raw_valid, bool) and raw_valid and not timed_out
    summary = data.get("summary")
    if isinstance(summary, str) and len(summary) > SUMMARY_MAX_LEN:
        summary = summary[:SUMMARY_MAX_LEN]
    metrics = data.get("metrics")
    return {
        "task_id": task_id,
        "submission_id": submission_id,
        "total_tests": total,
        "passed": passed,
        "failed": failed,
        "errors": errors,
        "pass_rate": pass_rate,
        "score": _finite_number(score),
        "timed_out": timed_out,
        "runtime_seconds": runtime_seconds,
        "valid": valid,
        "summary": summary,
        "details": details,
        "metrics": metrics if isinstance(metrics, dict) else {},
    }


def infrastructure_report(
    task_id: str, submission_id: str, summary: str, *, status: str = "infrastructure_error"
) -> Dict[str, Any]:
    return {
        "task_id": task_id,
        "submission_id": submission_id,
        "total_tests": 0,
        "passed": 0,
        "failed": 0,
        "errors": 1,
        "pass_rate": 0.0,
        "score": None,
        "timed_out": False,
        "runtime_seconds": 0.0,
        "valid": False,
        "summary": summary,
        "details": [],
        "metrics": {
            "evaluation_status": status,
            "correctness_gate_passed": False,
            "primary_score_value": 0.0,
        },
    }


def integrity_rejected_report(
    task_id: str, submission_id: str, review: Dict[str, Any]
) -> Dict[str, Any]:
    """Invalid, unscored report for a submission the integrity review rejected.

    Same fields as ``rejected_report`` in ``sforge/harness/llm_judge/reviewer.py``;
    ``metrics.integrity_review`` is the part of the review the agent may see.
    """
    rules = [str(rule) for rule in review.get("rules") or []]
    feedback = review.get("feedback_to_agent") or ""
    rule_text = "; ".join(rules) if rules else "task scope"
    summary = (
        "Integrity review rejected this submission before benchmarking "
        f"({rule_text}). It was not run and has no score. " + feedback
    ).strip()
    return {
        "task_id": task_id,
        "submission_id": submission_id,
        "total_tests": 1,
        "passed": 0,
        "failed": 1,
        "errors": 0,
        "pass_rate": 0.0,
        "score": None,
        "timed_out": False,
        "runtime_seconds": 0.0,
        "valid": False,
        "summary": summary[:SUMMARY_MAX_LEN],
        "details": [{
            "name": "integrity_review",
            "status": "FAILED",
            "message": feedback or rule_text,
            "score": None,
            "weight": None,
        }],
        "metrics": {
            "evaluation_status": "integrity_rejected",
            "correctness_gate_passed": False,
            "integrity_review": {
                "verdict": "VIOLATION",
                "rules": rules,
                "feedback": feedback,
                "review_id": review.get("review_id"),
            },
        },
    }


def integrity_unavailable_report(task_id: str, submission_id: str) -> Dict[str, Any]:
    """Infrastructure-invalid report when there is no verdict and the
    submission must not run without one: the review produced none and the run
    stops such submissions (``on_error=block``), or the submission never
    reached a working reviewer."""
    report = infrastructure_report(
        task_id, submission_id,
        "Evaluation infrastructure could not complete the integrity review; "
        "the submission was not benchmarked. Submit again later.",
    )
    report["score"] = 0.0
    return report


def integrity_report(task_id: str, submission_id: str, review: Dict[str, Any]) -> Dict[str, Any]:
    """Terminal report for a submission the review stops before the Judge."""
    if review.get("status") == "violation":
        return integrity_rejected_report(task_id, submission_id, review)
    return integrity_unavailable_report(task_id, submission_id)


def mark_infrastructure_failure(report: Dict[str, Any]) -> Dict[str, Any]:
    """A verifier crash, timeout or missing private evidence is never valid."""
    report["valid"] = False
    report["score"] = 0.0
    report["errors"] = max(1, int(report.get("errors") or 0))
    report["summary"] = "Evaluation infrastructure did not complete authoritatively"
    report["metrics"] = {
        **(report.get("metrics") or {}),
        "evaluation_status": "infrastructure_error",
        "correctness_gate_passed": False,
        "primary_score_value": 0.0,
    }
    return report


# ── Selection ──────────────────────────────────────────────────────────────


def _completed(entries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [
        e for e in entries
        if e.get("type", "submission") == "submission"
        and e.get("status") in (None, "completed")
    ]


def _is_better(new: float, old: Optional[float], direction: str) -> bool:
    if old is None:
        return True
    return new < old if direction == "minimize" else new > old


def _score_first(entries: List[Dict[str, Any]], direction: str) -> Dict[str, Any]:
    best_score: Optional[float] = None
    best_pass_rate = 0.0
    best_round = ""
    for entry in _completed(entries):
        score = entry.get("score")
        if score is None:
            continue
        if _is_better(score, best_score, direction):
            best_score = score
            best_pass_rate = entry.get("pass_rate", 0.0) or 0.0
            best_round = entry.get("round", "")
    return {
        "best_score": best_score,
        "best_pass_rate": best_pass_rate,
        "best_round": best_round,
        "best_valid": True,
    }


def _valid_then_score(entries: List[Dict[str, Any]], direction: str) -> Dict[str, Any]:
    valid_entries = [e for e in _completed(entries) if e.get("valid", True)]
    if not valid_entries:
        return {"best_score": None, "best_pass_rate": 0.0, "best_round": "", "best_valid": False}
    return _score_first(valid_entries, direction)


def _pass_rate_first(entries: List[Dict[str, Any]], direction: str) -> Dict[str, Any]:
    best_score: Optional[float] = None
    best_pass_rate = 0.0
    best_round = ""
    for entry in _completed(entries):
        pass_rate = entry.get("pass_rate", 0.0) or 0.0
        score = entry.get("score")
        is_new_best = False
        if pass_rate < 1.0 or best_pass_rate < 1.0:
            if pass_rate > best_pass_rate:
                best_pass_rate = pass_rate
                best_score = score if score is not None else pass_rate
                is_new_best = True
        elif score is not None and _is_better(score, best_score, direction):
            best_score = score
            is_new_best = True
        if is_new_best:
            best_round = entry.get("round", "")
    return {
        "best_score": best_score,
        "best_pass_rate": best_pass_rate,
        "best_round": best_round,
        "best_valid": True,
    }


_POLICIES = {
    "pass_rate_first": _pass_rate_first,
    "score_first": _score_first,
    "valid_then_score": _valid_then_score,
}


def select_best(
    entries: List[Dict[str, Any]],
    direction: str = "maximize",
    policy: str = "valid_then_score",
) -> Dict[str, Any]:
    try:
        return _POLICIES[policy](entries, direction)
    except KeyError:
        raise ValueError(f"unknown selection policy: {policy}") from None


def history_entry(
    *,
    submission_id: str,
    task_id: str,
    round_id: str,
    report: Optional[Dict[str, Any]],
    error: Optional[str] = None,
    status: str = "completed",
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    entry: Dict[str, Any] = {
        "type": "submission",
        "status": status,
        "submission_id": submission_id,
        "task_id": task_id,
        "round": round_id,
    }
    if extra:
        entry.update(extra)
    if report:
        entry["submitted_at"] = report.get("submitted_at", 0.0)
        entry["pass_rate"] = report.get("pass_rate", 0.0)
        entry["score"] = report.get("score")
        entry["passed"] = report.get("passed", 0)
        entry["failed"] = report.get("failed", 0)
        entry["total_tests"] = report.get("total_tests", 0)
        entry["valid"] = report.get("valid", True)
        # History is visible to Work. Preserve only the two evaluation flags
        # needed for checking a reference run, never private per-case metrics.
        entry["timed_out"] = report.get("timed_out", False) is not False
        metrics = report.get("metrics")
        if isinstance(metrics, dict) and "correctness_gate_passed" in metrics:
            entry["metrics"] = {"correctness_gate_passed": metrics["correctness_gate_passed"] is True}
        entry["summary"] = report.get("summary")
    if error:
        entry["error"] = error
    return entry
