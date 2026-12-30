"""Only a trusted per-trial dispatcher may request an ephemeral native Judge."""
from dataclasses import replace
from hashlib import sha256
import io
import json
import socket
from unittest.mock import MagicMock

import pytest

from infrathon_runtime import dispatch, evaluate, spec

from _harbor_support import TASKS

SERVING = next(TASKS.glob("concurrent-*/tests/infrathon.json"))
PAYLOAD = b"one immutable submission"
CONTEXT = dict(submission_id="a" * 32, run_id="run-1", round_id="agent-1",
               private={"EVALUATION_PHASE": "interactive"})


@pytest.mark.parametrize("invalid", [
    {"public_eval_timeout": -1}, {"public_eval_timeout": 999999}, {"public_eval_timeout": True},
    {"public_eval_cmd": ""}, {"host_adapter": "minference-v3"}, {"host_adapter": "bad"},
    {"public_private_artifact_path": "/logs/verifier/./kvbench-private-evidence.json"},
    {"rescale": {"kind": "linear", "lower": 1, "upper": 1}},
    {"rescale": {"kind": "linear", "lower": float("-inf"), "upper": 10}}, {"rescale": {}},
])
def test_reject_unsupported_public_contract(invalid):
    raw = json.loads(SERVING.read_text())
    raw["judge"].update(invalid)
    with pytest.raises(ValueError):
        spec.parse_spec(raw)


def request():
    return dict(submission_id=CONTEXT["submission_id"], run_id=CONTEXT["run_id"], round_id="agent-1",
                phase="interactive", sha256=sha256(PAYLOAD).hexdigest(), length=len(PAYLOAD))


@pytest.mark.parametrize("changes", [
    {"command": "never executed"}, {"socket": "/tmp/test"}, {"sha256": "0" * 64},
    {"length": -1}, {"length": dispatch.MAX_BYTES + 1}, {"length": len(PAYLOAD) + 1}, {"length": True},
])
def test_only_bounded_data_and_matching_digest_are_permitted(changes):
    stream = io.BytesIO(dispatch.encode(dict(request(), **changes)) + PAYLOAD)
    with pytest.raises(ValueError):
        dispatch.receive(stream)


def test_reject_unterminated_and_oversized_headers():
    for data in (b"{}", b"[]\n", b" " * dispatch.HEADER_SIZE + b"{}\n"):
        with pytest.raises(ValueError):
            dispatch.header(io.BytesIO(data))
    with pytest.raises(ValueError):
        dispatch.encode({"msg": "x" * dispatch.HEADER_SIZE})


@pytest.fixture
def endpoint(monkeypatch, tmp_path):
    record = spec.parse_spec(json.loads(SERVING.read_text()))
    evidence = tmp_path / "private.json"
    record = replace(record, judge=replace(record.judge, private_artifact_paths=(str(evidence),)))
    client, host = socket.socketpair()
    with client, host:
        host.settimeout(2)
        # Connect to the local socketpair instead of the operational mount.
        adapter = MagicMock(wraps=client)
        adapter.connect.side_effect = lambda location: None
        adapter.__enter__.return_value = adapter
        monkeypatch.setattr(dispatch.socket, "socket", lambda *_: adapter)

        def run(data):
            host.sendall(data)
            host.shutdown(socket.SHUT_WR)
            return dispatch.remote_evaluation(record, CONTEXT, PAYLOAD, tmp_path)

        yield host, run, evidence


def ack(**values):
    fields = dict(cleaned=True, sha256=request()["sha256"], submission_id=request()["submission_id"],
                  status="complete", elapsed=0.2, timed_out=False, exit_code=0, overflow=False)
    fields.update(values)
    return dispatch.encode(fields)


@pytest.mark.parametrize("data", [b"", b"bad\n", ack(cleaned=False), ack(submission_id="b" * 32),
                                  ack(sha256="f" * 64)])
def test_cannot_release_work_without_matching_cleanup_receipt(endpoint, data):
    _, run, evidence = endpoint
    with pytest.raises(evaluate.JudgeCleanupUnknown):
        run(data)
    assert not evidence.exists()


def test_socket_transports_only_the_fixed_request_and_private_evidence(endpoint):
    host, run, evidence = endpoint
    output = b'>>>>> Start Structured Result\n{"valid":true,"score":99}\n>>>>> End Structured Result\n'
    payload = b'{"private":true}'
    result = run(ack(artifacts=[len(payload)], output=len(output)) + output + payload)
    with host.makefile("rb") as stream:
        assert dispatch.receive(stream) == (request(), PAYLOAD)
    assert result["output"] == output.decode() and result["exit_code"] == 0
    assert evidence.read_bytes() == payload
    assert evidence.stat().st_mode & 0o077 == 0


def test_do_not_accept_debug_json_without_formal_markers(endpoint):
    _, run, _ = endpoint
    with pytest.raises(ValueError, match="marker"):
        run(ack(artifacts=[None], output=2) + b"{}")
