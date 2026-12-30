"""Stand-in for ``sforge.harness.grading`` (not upstream code).

``llm_judge.reviewer`` builds its terminal reports from these two classes.
The Harbor Judge writes its own report dictionaries
(``infrathon_runtime.grading``); these exist so the upstream module imports
and its report helpers keep working.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class EvalDetail:
    name: str
    status: str
    message: str | None = None
    score: float | None = None
    weight: float | None = None


@dataclass
class EvalReport:
    task_id: str
    submission_id: str
    total_tests: int = 0
    passed: int = 0
    failed: int = 0
    errors: int = 0
    pass_rate: float = 0.0
    score: float | None = None
    score_0_100: float | None = None
    timed_out: bool = False
    runtime_seconds: float = 0.0
    valid: bool = True
    summary: str | None = None
    details: list[EvalDetail] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    submitted_at: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
