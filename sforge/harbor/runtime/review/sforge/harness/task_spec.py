"""Stand-in for ``sforge.harness.task_spec`` (not upstream code).

The integrity review reads a handful of task fields.  They come from
``tests/llm_judge/task.json``, which ``sforge/harbor/metadata.py`` derives
from the SForge task JSON.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class WorkSpec:
    specs_dir: str = ""
    agent_query: str = ""


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    cwd: str
    submit_paths: list[str]
    submit_exclude: list[str]
    work: WorkSpec = field(default_factory=WorkSpec)
    candidate_identity_exclude: list[str] = field(default_factory=list)
    version_enumeration: dict | None = None
    judge_image_key: str = "harbor.judge"
    work_image_key: str = "harbor.work"


def _strings(value: Any, label: str) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"{label} must be a list of strings")
    return list(value)


def parse_review_task(data: dict[str, Any]) -> TaskSpec:
    if data.get("schema_version") != 1:
        raise ValueError("unsupported review task schema_version")
    cwd = data.get("cwd")
    if not isinstance(cwd, str) or not cwd.startswith("/"):
        raise ValueError("cwd must be an absolute path")
    enumeration = data.get("version_enumeration")
    if enumeration is not None and not isinstance(enumeration, dict):
        raise ValueError("version_enumeration must be an object")
    task_id = str(data["task_id"])
    return TaskSpec(
        task_id=task_id,
        cwd=cwd.rstrip("/") or "/",
        submit_paths=_strings(data.get("submit_paths"), "submit_paths"),
        submit_exclude=_strings(data.get("submit_exclude"), "submit_exclude"),
        work=WorkSpec(
            specs_dir=str(data.get("specs_dir") or ""),
            agent_query=str(data.get("agent_query") or ""),
        ),
        candidate_identity_exclude=[
            item.rstrip("/")
            for item in _strings(data.get("candidate_identity_exclude"), "candidate_identity_exclude")
        ],
        version_enumeration=enumeration,
        judge_image_key=f"harbor.judge.{task_id}",
        work_image_key=f"harbor.work.{task_id}",
    )


def load_review_task(path: str | Path) -> TaskSpec:
    with open(path, encoding="utf-8") as stream:
        return parse_review_task(json.load(stream))
