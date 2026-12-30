import json
import math

from infrathon_runtime import final, spec as spec_module

from _harbor_support import LMCACHE, TASKS

TASK = TASKS / LMCACHE


def load_spec():
    return spec_module.parse_spec(json.loads((TASK / "tests" / "infrathon.json").read_text()))


def round_entry(round_id, score, valid=True):
    return {"type": "submission", "status": "completed", "round": round_id, "score": score,
            "valid": valid, "pass_rate": 1.0, "task_id": "t", "submission_id": round_id}


def report(score, valid=True):
    return {"valid": valid, "score": score, "pass_rate": 1.0, "summary": "s", "metrics": {}}


def test_best_of_interactive_and_final():
    spec = load_spec()
    history = {"run_id": "r", "entries": [round_entry("agent-1", 10.0), round_entry("agent-2", 30.0)]}
    result = final.build_result(spec, history, report(20.0), None, "sid")
    assert (result["score"], result["best_round"], result["best_is_final"]) == (30.0, "agent-2", False)
    reward = final.reward_from_result(spec, result)
    assert reward["reward"] == 30.0 and reward["final_score"] == 20.0 and reward["valid"] == 1.0
    assert reward["interactive_submissions"] == 2.0


def test_final_can_be_the_best_and_invalid_rounds_do_not_count():
    spec = load_spec()
    history = {"run_id": "r", "entries": [round_entry("agent-1", 99.0, valid=False)]}
    result = final.build_result(spec, history, report(20.0), None, "sid")
    assert (result["score"], result["best_round"], result["best_is_final"]) == (20.0, "manual-1", True)


def test_nothing_valid_gives_the_invalid_reward():
    spec = load_spec()
    result = final.build_result(spec, None, report(0.0, valid=False), "note", "sid")
    reward = final.reward_from_result(spec, result)
    assert result["valid"] is False and reward["reward"] == 0.0 and reward["valid"] == 0.0
    assert all(isinstance(v, float) and math.isfinite(v) for v in reward.values())


def test_missing_final_snapshot_keeps_interactive_best():
    spec = load_spec()
    history = {"run_id": "r", "entries": [round_entry("agent-1", 10.0)]}
    result = final.build_result(spec, history, None, "no final snapshot was captured", "sid")
    assert result["score"] == 10.0 and result["final"]["evaluated"] is False


def test_collection_reports_interrupted_and_unrecorded_rounds(tmp_path, monkeypatch):
    monkeypatch.setattr(final, "EXPORT_DIR", str(tmp_path))
    history = {"run_id": "r", "entries": [round_entry("agent-1", 10.0)]}
    rounds = tmp_path / "rounds"
    (rounds / "agent-1").mkdir(parents=True)
    (rounds / "agent-2").mkdir()
    (rounds / "agent-2" / "report.json").write_text(json.dumps(report(99)))
    assert final.collection_status(history, False) == {
        "complete": False, "judge_closed": False, "final_snapshot_available": False,
        "unrecorded_rounds": ["agent-2"],
    }
    # A provisional report is never promoted into history.
    assert final.build_result(load_spec(), history, None, "missing", "s")["score"] == 10
    closed = tmp_path / "closed.json"
    closed.write_text(json.dumps({"run_id": "r", "rounds": 2}))
    assert not final.collection_status(history, True)["complete"]
    history["entries"].append({"round": "agent-2", "status": "error"})
    assert final.collection_status(history, True)["complete"]
    assert not final.collection_status(history, False)["complete"]
    closed.write_text(json.dumps({"run_id": "different", "rounds": 2}))
    assert not final.collection_status(history, True)["judge_closed"]
