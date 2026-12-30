import json

import pytest

from infrathon_runtime import grading


def wrap(result, noise="compiling...\n"):
    return (
        "+ echo '>>>>> Start Test Output'\n>>>>> Start Test Output\n" + noise
        + ">>>>> Start Structured Result\n" + json.dumps(result) + "\n>>>>> End Structured Result\n"
        + ">>>>> End Test Output\nExit code: 0\n"
    )


@pytest.mark.parametrize("raw", [
    '{"score": 1, "score": 7}', '{"metric": {"rate": 0, "rate": 1}}',
    '{"score": NaN}', '{"score": Infinity}', '{"score": 1e999}', 'true', '[]',
])
def test_serving_strict_parser_refuses_ambiguous_reports(raw):
    text = grading.START_RESULT + "\n" + raw + "\n" + grading.END_RESULT
    with pytest.raises(ValueError):
        grading.strict_structured_result(text)


def test_serving_diagnostics_cannot_replace_or_override_a_result():
    text = grading.extract_test_output(wrap({"score": 7, "valid": True}))
    assert grading.strict_structured_result(text)["score"] == 7
    for malformed in (text * 2, '{"valid":true,"score":7}', grading.END_RESULT + grading.START_RESULT):
        with pytest.raises(ValueError):
            grading.strict_structured_result(malformed)


def test_structured_result_becomes_report():
    report = grading.grade_structured(
        "task", "sub", wrap({"valid": True, "score": 12.5, "summary": "ok",
                             "details": [{"name": "a", "status": "PASSED"},
                                         {"name": "b", "status": "FAILED", "message": "m"}],
                             "metrics": {"primary_score_name": "gbps"}}),
        timed_out=False, runtime_seconds=3.0)
    assert report["valid"] is True and report["score"] == 12.5
    assert (report["passed"], report["failed"], report["total_tests"]) == (1, 1, 2)
    assert report["pass_rate"] == 0.5
    assert report["metrics"]["primary_score_name"] == "gbps"


def test_timeout_or_missing_valid_is_never_valid():
    output = wrap({"valid": True, "score": 1.0})
    assert grading.grade_structured("t", "s", output, timed_out=True, runtime_seconds=1)["valid"] is False
    output = wrap({"score": 1.0})
    assert grading.grade_structured("t", "s", output, timed_out=False, runtime_seconds=1)["valid"] is False
    assert grading.grade_structured("t", "s", "garbage", timed_out=False, runtime_seconds=1)["valid"] is False


def test_infrastructure_failure_zeroes_the_score():
    report = grading.grade_structured("t", "s", wrap({"valid": True, "score": 9.0}),
                                      timed_out=False, runtime_seconds=1)
    grading.mark_infrastructure_failure(report)
    assert report["valid"] is False and report["score"] == 0.0
    assert report["metrics"]["evaluation_status"] == "infrastructure_error"


def entry(round_id, score, valid=True, status="completed"):
    return {"type": "submission", "status": status, "round": round_id, "score": score,
            "valid": valid, "pass_rate": 1.0}


def test_valid_then_score_ignores_invalid_and_unfinished_rounds():
    entries = [entry("agent-1", 5.0), entry("agent-2", 99.0, valid=False),
               entry("agent-3", 7.0), entry("agent-4", 50.0, status="error")]
    best = grading.select_best(entries, "maximize", "valid_then_score")
    assert (best["best_round"], best["best_score"], best["best_valid"]) == ("agent-3", 7.0, True)


def test_public_debug_cannot_outrank_formal_submissions_or_turn_into_a_grade():
    public = dict(entry("public-1", 180.0), type="public")
    invalid = entry("agent-2", 150.0, valid=False)
    attempts = [public, entry("agent-1", 101.0), invalid, entry("final", 96.0)]
    best = grading.select_best(attempts, "maximize", "valid_then_score")
    assert (best["best_round"], best["best_score"]) == ("agent-1", 101.0)
    without_valid = grading.select_best([invalid, public], "maximize", "valid_then_score")
    assert without_valid["best_valid"] is False and without_valid["best_score"] is None


def test_minimize_direction_and_no_valid_entry():
    entries = [entry("agent-1", 5.0), entry("agent-2", 3.0)]
    assert grading.select_best(entries, "minimize", "valid_then_score")["best_round"] == "agent-2"
    none = grading.select_best([entry("agent-1", 5.0, valid=False)], "maximize", "valid_then_score")
    assert none["best_valid"] is False and none["best_score"] is None


def test_first_of_equal_scores_wins():
    entries = [entry("agent-1", 5.0), entry("manual-1", 5.0)]
    assert grading.select_best(entries, "maximize", "valid_then_score")["best_round"] == "agent-1"
