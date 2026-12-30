"""Restricted request protocol for task operators that need an ephemeral native Judge.

A request contains one identity, one phase and a compressed submission. Host paths,
commands, images, credentials, devices and mounts are never selected by a peer.
Responses contain bounded stdout and evidence in task-declared order.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import socket
from typing import BinaryIO

from . import grading
from .archive import MAX_BYTES
from .evaluate import JudgeCleanupUnknown, OUTPUT_MAX_BYTES, PRIVATE_ARTIFACT_MAX_BYTES, _write_private

SOCKET_PATH = "/run/infrathon-host/judge.sock"
HEADER_SIZE = 4096
OVERHEAD = 240


def encode(value):
    raw = json.dumps(value, allow_nan=False, separators=(",", ":")).encode() + b"\n"
    if len(raw) > HEADER_SIZE:
        raise ValueError("Judge request header too large")
    return raw


def header(stream: BinaryIO):
    data = stream.readline(HEADER_SIZE + 1)
    if len(data) > HEADER_SIZE or not data.endswith(b"\n"):
        raise ValueError("Invalid Judge header")
    result = json.loads(data)
    if not isinstance(result, dict):
        raise ValueError("Expected a Judge header object")
    return result


def chunk(stream: BinaryIO, size: int, maximum: int) -> bytes:
    if type(size) is not int or not 0 <= size <= maximum:
        raise ValueError("Invalid Judge frame size")
    value = stream.read(size)
    if len(value) != size:
        raise ValueError("Truncated Judge frame")
    return value


def receive(stream: BinaryIO):
    request = header(stream)
    if set(request) != {"submission_id", "run_id", "round_id", "phase", "sha256", "length"}:
        raise ValueError("Invalid Judge request schema")
    archive = chunk(stream, request["length"], MAX_BYTES)
    if hashlib.sha256(archive).hexdigest() != request["sha256"]:
        raise ValueError("Judge request archive mismatch")
    return request, archive


def remote_evaluation(spec, context, archive, out_dir):
    request = {key: context[key] for key in ("submission_id", "run_id", "round_id")}
    request.update(phase=context["private"]["EVALUATION_PHASE"], length=len(archive),
                   sha256=hashlib.sha256(archive).hexdigest())
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.settimeout(20)
        connection.connect(SOCKET_PATH)
        with connection.makefile("rb") as stream:
            try:
                connection.sendall(encode(request))
                connection.sendall(archive)
                connection.settimeout(spec.judge.eval_timeout + OVERHEAD)
                result = header(stream)
            except (OSError, ValueError) as exc:
                raise JudgeCleanupUnknown("Lost native Judge before cleanup acknowledgement") from exc
            if (result.get("cleaned") is not True or result.get("sha256") != request["sha256"]
                    or result.get("submission_id") != request["submission_id"]):
                raise JudgeCleanupUnknown("Missing native Judge cleanup acknowledgement")
            if result.get("status") != "complete":
                raise RuntimeError("Native Judge did not complete. Inspect the private operator log.")
            sizes = result["artifacts"]
            if len(sizes) != len(spec.judge.private_artifact_paths):
                raise ValueError("Unexpected Judge artifact count")
            output = chunk(stream, result["output"], OUTPUT_MAX_BYTES)
            _write_private(os.path.join(out_dir, "test_output.txt"), output)
            for path, size in zip(spec.judge.private_artifact_paths, sizes):
                if size is not None:
                    _write_private(path, chunk(stream, size, PRIVATE_ARTIFACT_MAX_BYTES))
    elapsed = result["elapsed"]
    if not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError("Unexpected Judge runtime")
    text = output.decode("utf-8", "replace")
    if spec.judge.public_eval_cmd and not result["timed_out"] and result["exit_code"] == 0:
        # The serving task forbids the generic parser's diagnostic JSON fallback.
        grading.strict_structured_result(grading.extract_test_output(text))
    return dict(exit_code=result["exit_code"], timed_out=result["timed_out"], elapsed=elapsed,
                output_limit_exceeded=result["overflow"], output=text)
