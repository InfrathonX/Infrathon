"""Task specification consumed by the Judge-side runtime.

``tests/infrathon.json`` is the Harbor-side successor of the SForge task JSON
(``tasks/<task_id>.json``).  It keeps the fields the Judge needs to evaluate an
archive and drops everything the SForge host launcher used to own.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

DEFAULT_SPEC_PATH = "/opt/infrathon/task.json"

INBOX_DIR = "/infrathon/inbox"
OUTBOX_DIR = "/infrathon/outbox"
STATE_DIR = "/var/lib/infrathon"
EXPORT_DIR = STATE_DIR + "/export"
CONTROL_DIR = STATE_DIR + "/control"
FINAL_SNAPSHOT_NAME = "final_submission.tar.gz"

# Exchange with the reviewer sidecar (LLM integrity review).  Like the Work
# exchange, each direction is one volume that only its writer can modify.
REVIEW_IN_DIR = "/infrathon/review-in"      # Judge writes, reviewer reads
REVIEW_OUT_DIR = "/infrathon/review-out"    # reviewer writes, Judge reads
REVIEW_READY_NAME = "ready.json"
REVIEW_HEARTBEAT_NAME = "heartbeat"
REVIEW_CONFIG_NAME = "review.json"          # in the export: how the run was reviewed
FINAL_REVIEW_NAME = "final_review.json"     # in the export: review of the final snapshot


@dataclass(frozen=True)
class JudgeSpec:
    eval_cmd: str
    eval_timeout: int
    parser: str = "structured_json"
    private_artifact_paths: Tuple[str, ...] = ()
    optional_private_artifact_paths: Tuple[str, ...] = ()
    score_direction: str = "maximize"
    selection: str = "valid_then_score"
    workdir: str = "/"
    # Locations restored to their image state before every evaluation, in
    # addition to the ones discovered by the writable-path scan.
    reset_paths: Tuple[str, ...] = ()
    reset_scan: bool = True
    reset_max_bytes: int = 2 * 1024 ** 3
    reset_cmd: Optional[str] = None
    final_round_id: str = "manual-1"
    invalid_reward: float = 0.0
    private_context: Dict[str, Any] = field(default_factory=dict)
    host_adapter: Optional[str] = None
    public_eval_cmd: Optional[str] = None
    public_eval_timeout: Optional[int] = None
    public_private_artifact_path: Optional[str] = None
    rescale: Optional[Dict[str, Any]] = None


@dataclass(frozen=True)
class GpuSpec:
    required: bool = True
    idle_memory_mib: int = 128
    idle_wait_seconds: int = 60


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    cwd: str
    submit_paths: Tuple[str, ...]
    submit_exclude: Tuple[str, ...]
    judge: JudgeSpec
    gpu: GpuSpec
    cooldown_seconds: Optional[int] = 300
    max_submissions: Optional[int] = None
    pre_submit_hook: Optional[str] = None

    @property
    def interactive_round_prefix(self) -> str:
        return "agent"


def _strings(value: Any, label: str) -> Tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list) or not all(isinstance(v, str) and v for v in value):
        raise ValueError(f"{label} must be a list of non-empty strings")
    return tuple(value)


def parse_spec(data: Dict[str, Any]) -> TaskSpec:
    if data.get("schema_version") != 1:
        raise ValueError("unsupported infrathon.json schema_version")
    judge_data = data.get("judge")
    if not isinstance(judge_data, dict):
        raise ValueError("infrathon.json lacks a judge section")
    direction = judge_data.get("score_direction", "maximize")
    if direction not in ("maximize", "minimize"):
        raise ValueError("judge.score_direction must be maximize or minimize")
    if judge_data.get("parser", "structured_json") != "structured_json":
        raise ValueError("only the structured_json parser is supported")
    cwd = data.get("cwd")
    if not isinstance(cwd, str) or not cwd.startswith("/"):
        raise ValueError("cwd must be an absolute path")
    private_paths = list(judge_data.get("private_artifact_paths") or [])
    single = judge_data.get("private_artifact_path")
    if single and single not in private_paths:
        private_paths.insert(0, single)
    judge = JudgeSpec(
        eval_cmd=str(judge_data["eval_cmd"]),
        eval_timeout=int(judge_data["eval_timeout"]),
        private_artifact_paths=_strings(private_paths, "private_artifact_paths"),
        optional_private_artifact_paths=_strings(
            judge_data.get("optional_private_artifact_paths"),
            "optional_private_artifact_paths",
        ),
        score_direction=direction,
        selection=str(judge_data.get("selection", "valid_then_score")),
        workdir=str(judge_data.get("workdir", "/")),
        reset_paths=_strings(judge_data.get("reset_paths"), "reset_paths"),
        reset_scan=bool(judge_data.get("reset_scan", True)),
        reset_max_bytes=int(judge_data.get("reset_max_bytes", 2 * 1024 ** 3)),
        reset_cmd=judge_data.get("reset_cmd"),
        final_round_id=str(judge_data.get("final_round_id", "manual-1")),
        invalid_reward=float(judge_data.get("invalid_reward", 0.0)),
        private_context=dict(judge_data.get("private_context") or {}),
        host_adapter=judge_data.get("host_adapter"),
        public_eval_cmd=judge_data.get("public_eval_cmd"),
        public_eval_timeout=judge_data.get("public_eval_timeout"),
        public_private_artifact_path=judge_data.get("public_private_artifact_path"),
        rescale=judge_data.get("rescale"),
    )
    if judge.host_adapter not in (None, "minference-v3", "concurrent-serving"):
        raise ValueError("unsupported Judge host adapter")
    if judge.eval_timeout <= 0:
        raise ValueError("judge.eval_timeout must be positive")
    if any(v is not None for v in (judge.public_eval_cmd, judge.public_eval_timeout,
                                    judge.public_private_artifact_path)):
        path = judge.public_private_artifact_path
        if (judge.host_adapter != "concurrent-serving" or
                not isinstance(judge.public_eval_cmd, str) or not judge.public_eval_cmd.strip() or
                type(judge.public_eval_timeout) is not int or
                not 0 < judge.public_eval_timeout <= judge.eval_timeout or
                not isinstance(path, str) or not os.path.isabs(path) or
                os.path.normpath(path) in map(os.path.normpath, judge.private_artifact_paths)):
            raise ValueError("public evaluation requires the serving adapter, a bounded timeout and separate evidence")
    if judge.rescale is not None:
        scale = judge.rescale
        if (not isinstance(scale, dict) or scale.get("kind") != "linear" or
                not all(type(scale.get(key)) in (float, int) and math.isfinite(scale[key])
                        for key in ("upper", "lower")) or scale["upper"] <= scale["lower"]):
            raise ValueError("unsupported rescaling configuration")
    gpu_data = data.get("gpu") or {}
    gpu = GpuSpec(
        required=bool(gpu_data.get("required", True)),
        idle_memory_mib=int(gpu_data.get("idle_memory_mib", 128)),
        idle_wait_seconds=int(gpu_data.get("idle_wait_seconds", 60)),
    )
    submission = data.get("submission") or {}
    cooldown = submission.get("cooldown_seconds", 300)
    max_submissions = submission.get("max_submissions")
    return TaskSpec(
        task_id=str(data["task_id"]),
        cwd=cwd.rstrip("/") or "/",
        submit_paths=_strings(data.get("submit_paths"), "submit_paths"),
        submit_exclude=_strings(data.get("submit_exclude"), "submit_exclude"),
        judge=judge,
        gpu=gpu,
        cooldown_seconds=None if cooldown is None else int(cooldown),
        max_submissions=None if max_submissions is None else int(max_submissions),
        pre_submit_hook=data.get("pre_submit_hook"),
    )


def load_spec(path: Optional[str] = None) -> TaskSpec:
    path = path or os.environ.get("INFRATHON_TASK_SPEC") or DEFAULT_SPEC_PATH
    with open(path, encoding="utf-8") as stream:
        spec = parse_spec(json.load(stream))
    expected = os.environ.get("INFRATHON_EXPECTED_TASK")
    if expected and spec.task_id != expected:
        raise ValueError("Judge image task ID differs from Compose. Rebuild this task before running.")
    return spec
