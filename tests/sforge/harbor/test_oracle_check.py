"""The reference run must exercise both evaluations, even if Harbor exits 0."""

import importlib.util
import json
import shutil
import subprocess
import sys

import pytest

from _harbor_support import LMCACHE, TASKS

pytest.importorskip("harbor")
# The checker as a download has it: next to the task it checks.
SPEC = importlib.util.spec_from_file_location("check_oracle", TASKS / LMCACHE / "tests/check_oracle.py")
oracle = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(oracle)


@pytest.fixture
def trial(tmp_path):
    folder = tmp_path / "job" / "trial"
    (folder / "verifier").mkdir(parents=True)

    def write(*, error=None, interactive=78.0, final=77.0, complete=True, score=None, task=oracle.TASK):
        digest = "sha256:" + oracle.Packager.compute_content_hash(task)[0]
        task_id = oracle.read(task / "tests/infrathon.json")["task_id"]
        count = int(interactive is not None)
        entries = [dict(task_id=task_id, status="completed", valid=True, score=interactive, passed=4,
                        total_tests=5, round="agent-1", submission_id="one")] if count else []
        if entries:
            raw = folder / "artifacts/var/lib/infrathon/export/rounds/agent-1/report.json"
            raw.parent.mkdir(parents=True, exist_ok=True)
            raw.write_text(json.dumps(dict(entries[0], timed_out=False, metrics={})))
        best = max(interactive or 0, final or 0) if score is None else score
        reward = dict(valid=1, final_valid=int(final is not None), reward=best,
                      best_interactive_score=interactive or 0, final_score=final or 0,
                      interactive_submissions=count, interactive_valid_submissions=count,
                      integrity_review_errors=0)
        report = dict(task_id=task_id, valid=True, collection={"complete": complete}, interactive_entries=entries,
                      score=best, final={"evaluated": final is not None,
                                         "report": {"task_id": task_id, "valid": final is not None, "score": final}})
        result = dict(reward_valid=True, exception_info=error, agent_info={"name": "oracle"},
                      verifier_environment_mode="separate", verifier_result={"rewards": reward})
        for filename, record in (
            ("result.json", result), ("lock.json", {"task": {"digest": digest}}),
            ("verifier/reward.json", reward), ("verifier/infrathon_result.json", report),
        ):
            (folder / filename).write_text(json.dumps(record))
        return folder
    return write


def test_check_oracle_accepts_either_winner(trial):
    assert oracle.check(trial().parent)["reward"] == 78
    assert oracle.check(trial(final=79))["reward"] == 79


@pytest.mark.parametrize(("prefix", "winner"), [("flash-kmeans", 77), ("qwen3-1p7b-orpo", 78)])
def test_correct_direction_across_tasks(trial, prefix, winner):
    task = next(TASKS.glob(prefix + "-*"))
    folder = trial(task=task, score=winner)
    assert oracle.check(folder, task=task)["reward"] == winner


@pytest.mark.parametrize("prefix,winner", [("lmcache-", 78), ("flash-kmeans-", 77), ("standalone-paged-", 78)])
def test_checker_runs_from_renamed_download(trial, tmp_path, prefix, winner):
    directory = tmp_path / "renamed"
    source = next(TASKS.glob(prefix + "*"))
    # Mimic the package filter, particularly when an evaluator has local jobs.
    for path in oracle.Packager.collect_files(source):
        target = directory / path.relative_to(source)
        target.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(path, target)
    folder = trial(task=directory, score=winner)
    result = subprocess.run([sys.executable, directory / "tests/check_oracle.py", folder.parent],
                            cwd=tmp_path, capture_output=True, text=True, timeout=30, check=True)
    assert json.loads(result.stdout)["reward"] == winner


@pytest.mark.parametrize("level", ["report", "interactive", "final"])
def test_reject_mixed_task_ids(trial, level):
    folder = trial()
    path = folder / "verifier/infrathon_result.json"
    data = oracle.read(path)
    section = {"report": data, "interactive": data["interactive_entries"][0], "final": data["final"]["report"]}[level]
    section["task_id"] = "unrelated"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="different task ID"):
        oracle.check(folder)


def test_reject_inconsistent_timeout(trial):
    folder = trial()
    path = folder / "verifier/infrathon_result.json"
    data = oracle.read(path)
    data["final"]["report"]["timed_out"] = True
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="timed out"):
        oracle.check(folder)


@pytest.mark.parametrize("phase", ["interactive", "final"])
@pytest.mark.parametrize("failure", [
    {"passed": 0, "total_tests": 1},
    {"metrics": {"correctness_gate_passed": False}},
    {"timed_out": True},
])
def test_reject_valid_reports_with_failed_reference_checks(trial, phase, failure):
    task = next(TASKS.glob("miles-qwen3-alfworld-*"))
    folder = trial(task=task, interactive=0, final=0)
    path = folder / "verifier/infrathon_result.json"
    data = oracle.read(path)
    report = data["interactive_entries"][0] if phase == "interactive" else data["final"]["report"]
    report.update(failure)
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="no tests passed|correctness gate|timed out"):
        oracle.check(folder, task)


def test_valid_zero_alone_is_not_a_correctness_failure(trial):
    task = next(TASKS.glob("miles-qwen3-alfworld-*"))
    assert oracle.check(trial(task=task, interactive=0, final=0), task)["reward"] == 0


@pytest.mark.parametrize("reason", ["timeout", "gate", "missing"])
def test_final_success_cannot_hide_interactive_failure_with_legacy_history(trial, reason):
    task = next(TASKS.glob("miles-qwen3-alfworld-*"))
    folder = trial(task=task, interactive=0, final=10)
    path = folder / "artifacts/var/lib/infrathon/export/rounds/agent-1/report.json"
    if reason == "missing":
        path.unlink()
    else:
        raw = oracle.read(path)
        raw.update(timed_out=reason == "timeout", metrics={"correctness_gate_passed": reason != "gate"})
        path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="timed out|correctness gate|Missing original"):
        oracle.check(folder, task)


@pytest.mark.parametrize(("change", "message"), [
    ({"error": {"exception_type": "NonZeroAgentExitCodeError"}, "interactive": None},
     "NonZeroAgentExitCodeError"),
    ({"interactive": None}, "one valid interactive"),
    ({"final": None}, "independent final"),
    ({"complete": False}, "incomplete"),
    ({"score": 0}, "Score mismatch"),
])
def test_reject_partial_or_inconsistent_run(trial, change, message):
    with pytest.raises(ValueError, match=message):
        oracle.check(trial(**change))


def test_reject_wrong_task_or_ambiguous_job(trial):
    folder = trial()
    (folder / "lock.json").write_text('{"task": {"digest": "sha256:other"}}')
    with pytest.raises(ValueError, match="different task"):
        oracle.check(folder)
    other = folder.parent / "retry"
    other.mkdir()
    (other / "result.json").write_text("{}")
    with pytest.raises(ValueError, match="single-trial"):
        oracle.check(folder.parent)
