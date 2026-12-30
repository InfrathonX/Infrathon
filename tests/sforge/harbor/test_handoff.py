"""Handoff failure paths. Never signal, inspect or clear the host's workload."""

import hashlib
import json
import os
import signal
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from infrathon_runtime import client, drain, evaluate, final, pause, server, spec, work_guard

SMOKE = Path(__file__).parent / "fixtures" / "smoke"


def test_mixed_image_is_rejected_before_work_starts(tmp_path, monkeypatch):
    ready = tmp_path / "ready"
    monkeypatch.setattr(work_guard, "READY", str(ready))
    settings = SMOKE / "client.json"
    correct = json.loads(settings.read_text())["task_id"]
    ready.write_text(json.dumps({"task_id": correct}))
    work_guard._verify_task(correct, settings)
    work_guard._verify_task(None, settings)
    with pytest.raises(RuntimeError, match="task ID"):
        work_guard._verify_task("wrong-compose", settings)
    ready.write_text(json.dumps({"task_id": "other-task"}))
    with pytest.raises(RuntimeError, match="task ID"):
        work_guard._verify_task(correct, settings)
    monkeypatch.setenv("INFRATHON_EXPECTED_TASK", "other-task")
    with pytest.raises(ValueError, match="task ID"):
        spec.load_spec(str(SMOKE / "spec.json"))


@pytest.fixture
def round_state(tmp_path, monkeypatch):
    for name in ("INBOX_DIR", "OUTBOX_DIR", "EXPORT_DIR", "CONTROL_DIR"):
        path = tmp_path / name
        path.mkdir()
        monkeypatch.setattr(server, name, str(path))
    (tmp_path / "OUTBOX_DIR" / "results").mkdir()
    data = json.loads((SMOKE / "spec.json").read_text())
    srv = server.JudgeServer(spec.parse_spec(data))
    events = []
    srv.log = Mock()
    srv.pristine = Mock()
    srv.pristine.clear_scratch.side_effect = lambda: events.append("scratch")
    srv._work_stopped = Mock(return_value=False)
    lease = Mock(held=True, directory=str(tmp_path))
    lease.hold.side_effect = lambda *a, **k: events.append("hold")
    lease.release.side_effect = lambda: events.append("release")
    lease.close.side_effect = lambda: events.append("close")
    monkeypatch.setattr(server, "WorkLease", lambda _: lease)
    monkeypatch.setattr(server, "read_request", lambda *a, **k: b"backup")
    monkeypatch.setattr(server, "stop_candidate_processes", lambda: events.append("clean") or [])

    def benchmark(*args, **kwargs):
        events.append("measure")
        return {"valid": True, "score": 42, "pass_rate": 1.0}
    monkeypatch.setattr(server, "evaluate_archive", benchmark)

    def run_round():
        srv._run_round("a" * 32, "agent-1", b"archive", time.time(), None)
        return srv.entries[-1]

    return SimpleNamespace(srv=srv, events=events, lease=lease, run=run_round)


def test_bidirectional_order(round_state):
    r = round_state
    assert r.run()["valid"]
    assert r.events == ["hold", "measure", "clean", "scratch", "release", "close"]


def test_no_measurement_without_verified_work_cleanup(round_state):
    r = round_state
    r.lease.hold.side_effect = RuntimeError("guard denied")
    r.lease.held = False
    assert r.run()["status"] == "error"
    assert "measure" not in r.events


def test_required_docker_pause_failure_cancels_measurement(round_state):
    r = round_state
    r.srv.pauser = Mock()
    r.srv.pauser.pause.return_value = False
    r.srv.pauser.state.return_value = "running"
    entry = r.run()
    assert entry["status"] == "error" and entry.get("score") is None
    assert r.events == ["hold", "clean", "scratch", "release", "close"]


def test_late_pause_failure_preserves_code_and_best_score(round_state):
    r = round_state
    assert r.run()["score"] == 42
    export = Path(server.EXPORT_DIR)
    failed = export / "rounds" / "agent-2"
    archive = b"latest candidate"

    def review(*args):
        assert (failed / "submission.tar.gz").read_bytes() == archive
        return {"status": "pass", "blocking": False}

    r.srv._integrity_review = review
    r.srv.pauser = Mock()
    r.srv.pauser.pause.return_value = False
    r.srv.pauser.state.return_value = "running"
    r.srv._run_round("b" * 32, "agent-2", archive, time.time(), None)
    assert r.srv.untrusted is None and r.events.count("measure") == 1
    path = failed / "submission.tar.gz"
    assert path.read_bytes() == archive and path.stat().st_mode & 0o777 == 0o600
    report = json.loads((failed / "report.json").read_text())
    assert not report["valid"] and report["score"] is None
    assert report["metrics"]["evaluation_status"] == "infrastructure_error"
    history = json.loads((export / "history.json").read_text())
    last = history["entries"][-1]
    assert last["archive_sha256"] == hashlib.sha256(archive).hexdigest()
    assert last["status"] == "error" and last["integrity_review"]["status"] == "pass"
    visible = json.loads((Path(server.OUTBOX_DIR) / "history.json").read_text())
    assert visible["best_round"] == "agent-1" and visible["best_score"] == 42
    assert "integrity_review" not in visible["entries"][-1]
    for snapshot in (None, {"valid": True, "score": 21}):
        result = final.build_result(r.srv.spec, history, snapshot, None, "end")
        assert (result["best_round"], result["score"]) == ("agent-1", 42)


def test_no_earlier_score_still_allows_final_evaluation(round_state):
    r = round_state
    r.lease.hold.side_effect = RuntimeError("guard denied")
    r.lease.held = False
    assert r.run()["status"] == "error"
    history = json.loads((Path(server.EXPORT_DIR) / "history.json").read_text())
    assert not final.build_result(r.srv.spec, history, None, "missing", "end")["valid"]
    result = final.build_result(r.srv.spec, history, {"valid": True, "score": 13}, None, "end")
    assert result["best_is_final"] and result["score"] == 13


def test_docker_unpause_failure_never_releases_agent_or_scores(round_state):
    r = round_state
    r.srv.pauser = Mock()
    r.srv.pauser.pause.return_value = True
    r.srv.pauser.state.return_value = "paused"
    r.srv.pauser.unpause.return_value = False
    assert r.run()["status"] == "error"
    assert r.srv.untrusted
    assert r.events == ["hold", "measure", "clean", "scratch", "close"]


def test_judge_survivor_forbids_release_and_all_later_submissions(round_state, monkeypatch):
    r = round_state
    monkeypatch.setattr(server, "stop_candidate_processes", lambda: [777])
    assert r.run()["status"] == "error"
    assert r.srv.untrusted and r.events == ["hold", "measure", "close"]
    r.srv.admit("b" * 32)
    result = Path(server.OUTBOX_DIR) / "results" / ("b" * 32 + ".json")
    assert json.loads(result.read_text())["http_status"] == 503


def test_interrupted_isolation_discards_provisional_score(round_state):
    r = round_state
    r.lease.release.side_effect = RuntimeError("Work ran during evaluation")
    result = r.run()
    assert result["status"] == "error" and not result.get("valid") and r.srv.untrusted


def test_lost_native_judge_acknowledgement_stops_work(round_state, monkeypatch):
    r = round_state
    monkeypatch.setattr(server, "evaluate_archive",
                        Mock(side_effect=evaluate.JudgeCleanupUnknown("native Judge unaccounted for")))
    assert r.run()["status"] == "error"
    assert r.srv.untrusted and r.events == ["hold", "clean", "scratch", "close"]
    r.srv.admit("b" * 32)
    result = Path(server.OUTBOX_DIR) / "results" / ("b" * 32 + ".json")
    assert json.loads(result.read_text())["http_status"] == 503


def test_public_debug_round_cannot_compete_with_submissions(round_state):
    r = round_state
    r.run()
    before = list(r.srv.entries)
    history = Path(server.EXPORT_DIR) / "history.json"
    snapshot = json.loads(history.read_text())
    r.srv._run_round("c" * 32, "public-1", b"test", time.time(), None)
    assert r.srv.entries == before
    assert json.loads(history.read_text()) == snapshot
    assert (Path(server.EXPORT_DIR) / "public/public-1/submission.tar.gz").is_file()


def test_benchmark_crash_still_cleans_before_release(round_state, monkeypatch):
    r = round_state
    monkeypatch.setattr(server, "evaluate_archive", Mock(side_effect=RuntimeError("boom")))
    assert r.run()["status"] == "error"
    assert r.events == ["hold", "clean", "scratch", "release", "close"]


def test_blocked_by_review_never_holds_work_or_benchmarks(round_state):
    r = round_state
    r.srv._integrity_review = Mock(return_value={"status": "violation", "blocking": True})
    assert not r.run()["valid"]
    assert r.events == []


def test_stopped_work_allows_an_accepted_round_to_finish(round_state):
    r = round_state
    r.srv._work_stopped.return_value = True
    assert r.run()["valid"]
    assert r.events == ["measure"]


def test_close_request_alone_never_skips_handoff(round_state):
    r = round_state
    del r.srv._work_stopped  # use the real check
    (Path(server.CONTROL_DIR) / "close").touch()
    r.lease.hold.side_effect = ConnectionRefusedError("Work did not stop")
    r.lease.held = False
    assert r.run()["status"] == "error"
    r.lease.hold.assert_called_once()
    assert "measure" not in r.events


def test_work_seal_is_scoped_to_the_current_judge(round_state, monkeypatch):
    srv = round_state.srv
    del srv._work_stopped
    srv.closed = True
    read = Mock(return_value=b"old")
    monkeypatch.setattr(server, "read_regular_file", read)
    assert not srv._work_stopped()
    read.assert_called_once_with(str(Path(server.INBOX_DIR) / ".work-guard/sealed"),
                                 max_bytes=32, owner_uid=0)
    read.return_value = srv.seal_id.encode()
    assert srv._work_stopped()
    read.side_effect = ValueError("wrong owner")
    assert not srv._work_stopped()
    srv.pauser = Mock()
    for state in ("running", "paused", "restarting", None):
        srv.pauser.state.return_value = state
        assert not srv._work_stopped()
    srv.pauser.state.return_value = "exited"
    assert srv._work_stopped()


def test_seal_acknowledges_only_successful_cleanup(tmp_path, monkeypatch):
    monkeypatch.setattr(work_guard.pwd, "getpwnam", lambda _: SimpleNamespace(pw_uid=1000))
    monkeypatch.setattr(work_guard, "PRIVATE", str(tmp_path))
    monkeypatch.setattr(work_guard, "READY", str(tmp_path / "ready"))
    quiet = Mock(side_effect=RuntimeError("still busy"))
    monkeypatch.setattr(work_guard, "_quiet", quiet)
    guard = work_guard.WorkGuard()
    (tmp_path / "ready").write_text(json.dumps({"seal_id": "f" * 32}))
    with pytest.raises(RuntimeError, match="still busy"):
        guard._seal()
    assert not guard.sealed and not (tmp_path / "sealed").exists()
    quiet.side_effect = None
    guard._seal()
    assert guard.sealed and (tmp_path / "sealed").read_bytes() == b"f" * 32
    monkeypatch.setattr(work_guard, "_workload", lambda: [object()])
    guard._check()
    quiet.assert_called_with(set(), guard.stopped)


def test_private_control_path_required(tmp_path):
    private = tmp_path / ".work-guard"
    private.symlink_to(tmp_path, target_is_directory=True)
    lease = pause.WorkLease(str(tmp_path))
    try:
        with pytest.raises(RuntimeError, match="untrusted"):
            lease.hold("a" * 32, 5, False)
    finally:
        lease.close()


def test_foreground_stopped_and_background_killed_by_identity(monkeypatch):
    p = work_guard.Process
    foreground, child, other = p(11, 1, 0, b"S"), p(12, 2, 11, b"S"), p(13, 3, 1, b"S")
    table = [foreground, child, other]
    events = []

    def fake_signal(process, sig):
        events.append((process.pid, sig))
        table.remove(process)
        if sig != signal.SIGKILL:
            table.append(process._replace(state=b"T" if sig == signal.SIGSTOP else b"S"))

    monkeypatch.setattr(work_guard, "_reap", lambda: None)
    monkeypatch.setattr(work_guard, "_workload", lambda: list(table))
    monkeypatch.setattr(work_guard, "_signal", fake_signal)
    stopped = set()
    assert work_guard._quiet({foreground.identity, child.identity}, stopped) == 1
    assert events == [(11, signal.SIGSTOP), (13, signal.SIGKILL), (12, signal.SIGSTOP)]
    table[0] = table[0]._replace(start=999)  # a PID reused while held
    work_guard._resume(stopped)
    assert events[3:] == [(12, signal.SIGCONT)]


def test_guard_refuses_host_execution(monkeypatch):
    monkeypatch.setattr(work_guard.os, "getpid", lambda: 123)
    with pytest.raises(RuntimeError, match="private Work"):
        work_guard._require_work_pid1()


def test_job_control_shell_resumes_only_after_its_child(monkeypatch):
    p = work_guard.Process
    table = {30: p(30, 7, 0, b"T"), 31: p(31, 8, 30, b"T"), 32: p(32, 9, 31, b"T")}
    resumed = []

    def send(process, sig):
        assert sig == signal.SIGCONT
        resumed.append(process.pid)
        table[process.pid] = process._replace(state=b"S")

    monkeypatch.setattr(work_guard, "_workload", lambda: list(table.values()))
    monkeypatch.setattr(work_guard, "_signal", send)
    work_guard._resume({proc.identity for proc in table.values()})
    assert resumed == [32, 31, 30]


def test_guard_does_not_approve_a_surviving_background_job(monkeypatch):
    monkeypatch.setattr(work_guard, "_reap", lambda: None)
    monkeypatch.setattr(work_guard, "_workload", lambda: [work_guard.Process(22, 2, 1, b"D")])
    monkeypatch.setattr(work_guard, "_signal", lambda *args: None)
    monkeypatch.setattr(work_guard, "SETTLE_SECONDS", 0.04)
    with pytest.raises(RuntimeError, match="did not become idle"):
        work_guard._quiet(set(), set())


def test_guard_registers_an_unexpected_resume_as_interference(monkeypatch):
    monkeypatch.setattr(work_guard.pwd, "getpwnam", lambda _: SimpleNamespace(pw_uid=1000))
    guard = work_guard.WorkGuard()
    guard.deadline = time.monotonic() + 30
    guard.lease = object()
    guard.keep = {(22, 2)}
    monkeypatch.setattr(work_guard, "_workload", lambda: [work_guard.Process(22, 2, 1, b"R")])
    quiet = Mock()
    monkeypatch.setattr(work_guard, "_quiet", quiet)
    guard._check()
    assert guard.violation
    quiet.assert_called_once_with(guard.keep, guard.stopped)


def test_private_judge_log_cap(tmp_path, monkeypatch, round_state):
    monkeypatch.setattr(server, "SERVER_LOG_LIMIT", 64)
    for _ in range(3):
        server.JudgeServer.log(round_state.srv, "X" * 42)
    assert (tmp_path / "EXPORT_DIR/server.log").stat().st_size == 64


def test_stdout_cap_rejects_excess_before_writing_it(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate, "OUTPUT_MAX_BYTES", 2048)
    command = "head -c 32768 /dev/zero"
    task = SimpleNamespace(judge=SimpleNamespace(eval_cmd=command, workdir=str(tmp_path)))
    result = evaluate._run_eval(task, str(tmp_path), 5)
    assert result["output_limit_exceeded"]
    assert (tmp_path / "test_output.txt").stat().st_size == 2048


def test_evaluation_timeout_with_closed_stdout(tmp_path):
    command = "exec bash -c 'exec 1>&- 2>&-; exec sleep 3'"
    task = SimpleNamespace(judge=SimpleNamespace(eval_cmd=command, workdir=str(tmp_path)))
    result = evaluate._run_eval(task, str(tmp_path), 0.2)
    assert result["timed_out"] and result["elapsed"] < 2.0


def test_submit_archive_is_bounded_while_packing(tmp_path, monkeypatch):
    monkeypatch.setattr(client, "MAX_BYTES", 512)
    (tmp_path / "file").write_bytes(os.urandom(16384))
    target = tmp_path / "test.tar.gz"
    with pytest.raises(SystemExit):
        client.build_archive({"cwd": str(tmp_path), "submit_paths": ["file"]}, str(target))
    assert not target.exists()


@pytest.mark.parametrize("match", [True, False, None])
def test_only_verified_handoff_snapshot_can_replace_failed_collect(tmp_path, monkeypatch, match):
    export = tmp_path / "export"
    (export / "rounds/agent-1").mkdir(parents=True)
    (export / "rounds/agent-1/submission.tar.gz").write_bytes(b"old v2")
    latest = b"v3 at handoff"
    record = {"work_paused_at_close": True, "inflight_round": "agent-1"}
    if match is not None:
        record["paused_snapshot_sha256"] = hashlib.sha256(latest if match else b"wrong").hexdigest()
    (export / "closed.json").write_text(json.dumps(record))
    monkeypatch.setattr(drain, "CONTROL_DIR", str(tmp_path / "control"))
    monkeypatch.setattr(drain, "EXPORT_DIR", str(export))
    monkeypatch.setattr(drain, "INBOX_DIR", str(tmp_path / "inbox"))
    monkeypatch.setattr(drain, "_review_final", lambda data: None)

    def read(path, owner_uid):
        assert owner_uid == 0
        if path.endswith("/.work-guard/paused.tar.gz"):
            return latest
        raise ValueError("paused Work")

    monkeypatch.setattr(drain, "read_request", read)
    assert drain.main(["--timeout", "0"]) == 0
    final = export / "final_submission.tar.gz"
    if match:
        assert final.read_bytes() == latest
    else:
        assert not final.exists()
