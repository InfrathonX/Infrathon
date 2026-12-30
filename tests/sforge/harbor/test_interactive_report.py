"""Keep checks on the complete interactive report even when history is compact."""

import json
from runpy import run_path

import pytest

from infrathon_runtime.grading import history_entry

from _harbor_support import LMCACHE, TASKS

check = run_path(str(TASKS / LMCACHE / "tests/check_interactive_report.py"))["check"]


@pytest.mark.parametrize("gate,timeout", [(False, False), (True, False), (False, True)])
def test_history_only_exports_the_required_flags(gate, timeout):
    entry = history_entry(submission_id="one", task_id="synthetic", round_id="agent-1",
                          report={"timed_out": timeout, "metrics": {
                              "correctness_gate_passed": gate, "private_per_case_results": ["private"]}})
    assert entry["timed_out"] is timeout
    assert entry["metrics"] == {"correctness_gate_passed": gate}
    assert "private" not in json.dumps(entry)


def write_trial(tmp_path, **changes):
    trial = tmp_path / "job/trial"
    raw = trial / "artifacts/var/lib/infrathon/export/rounds/agent-1/report.json"
    raw.parent.mkdir(parents=True)
    (trial / "verifier").mkdir()
    report = dict(task_id="synthetic", submission_id="one", valid=True, score=0,
                  timed_out=False, passed=4, total_tests=5, metrics={})
    report.update(changes)
    raw.write_text(json.dumps(report))
    entry = history_entry(submission_id="one", task_id="synthetic", round_id="agent-1", report=report)
    (trial / "verifier/infrathon_result.json").write_text(
        json.dumps(dict(task_id="synthetic", interactive_entries=[entry])))
    (trial / "result.json").write_text("{}")
    return trial, raw


@pytest.mark.parametrize("metrics", [{}, {"correctness_gate_passed": True}])
def test_accept_zero_with_no_failed_gate(tmp_path, metrics):
    trial, _ = write_trial(tmp_path, metrics=metrics)
    assert check(trial)["score"] == check(trial.parent)["score"] == 0


def test_accept_overall_judgment_without_individual_cases(tmp_path):
    trial, _ = write_trial(tmp_path, passed=0, total_tests=0)
    assert check(trial)["valid"]


@pytest.mark.parametrize("changes", [
    {"metrics": {"correctness_gate_passed": False}}, {"metrics": {"correctness_gate_passed": 1}},
    {"metrics": None}, {"timed_out": True}, {"passed": 0}, {"total_tests": -1},
    {"passed": 6}, {"passed": True}, {"valid": False}, {"task_id": "other"}, {"submission_id": "other"},
])
def test_reject_failed_or_unrelated_measurement(tmp_path, changes):
    trial, _ = write_trial(tmp_path, **changes)
    with pytest.raises(ValueError):
        check(trial)


def test_refuse_missing_or_external_artifact(tmp_path):
    trial, raw = write_trial(tmp_path)
    other = raw.rename(tmp_path / "different.json")
    with pytest.raises(ValueError, match="Missing"):
        check(trial)
    raw.symlink_to(other)
    with pytest.raises(ValueError, match="Missing"):
        check(trial)


def test_reject_inconsistent_score(tmp_path):
    trial, raw = write_trial(tmp_path)
    report = json.loads(raw.read_text())
    report["score"] = 2
    raw.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="score"):
        check(trial)
