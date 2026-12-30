"""Derive a Harbor task's prompt, Judge settings and review files from its SForge task JSON."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

# On Harbor the Judge is a container without a network, not a server, and an
# evaluation always stops Work, whichever GPUs the two sides use.
PROMPT_CHANGES = (
    ("send them to the judge server, and return", "send them to the judge, and return"),
    ("You should use these regularly to check your progress and identify issues.\n",
     "Run submissions in the foreground. During benchmarking, the submitting "
     "agent and its log pipeline pause and other background jobs are terminated, "
     "whether or not the Judge has GPUs of its own. Never detach the command "
     "(`nohup`, `setsid`, or `&` in a shell that exits): this session itself would "
     "be terminated. Save your work before submitting.\n"),
)


def prompt_generator(source: Path):
    """SForge's prompt generator from the exported release, not from the running checkout."""
    spec = importlib.util.spec_from_file_location("_infrathon_evolve_scripts",
                                                  source / "sforge/harness/evolve_scripts.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.generate_evolve_prompt


def instruction(task: Dict[str, Any], cooldown: int, source: Path, notes: Sequence[str] = ()) -> str:
    """The prompt SForge gives the agent, with the integrity review announced.

    ``notes`` correct what the workspace of a task says about its environment
    and what is different on Harbor.
    """
    text = prompt_generator(source)(task["work"]["agent_query"], task["submit_paths"],
                                    internet=task.get("internet", True),
                                    submission_cooldown=cooldown, integrity_review=True)
    for old, new in PROMPT_CHANGES:
        if text.count(old) != 1:
            raise ValueError(f"SForge's prompt changed. Recheck {old!r}.")
        text = text.replace(old, new)
    if notes:
        strategy = "### Strategy\n"
        if text.count(strategy) != 1:
            raise ValueError("SForge's prompt changed. Recheck its strategy section.")
        section = "".join(f"- {' '.join(note.split())}\n" for note in notes)
        text = text.replace(strategy, "### This Environment\n\nWhere the workspace documents or the task text "
                                      f"below say otherwise, this applies:\n\n{section}\n{strategy}")
    return text


def build_spec(task: Dict[str, Any], *, cooldown: int, judge_workdir: str, final_round_id: str,
               gpu: bool, pre_submit_hook: Optional[str]) -> Dict[str, Any]:
    """``tests/infrathon.json``: what the Judge runtime needs to know about the task."""
    judge = task["judge"]
    spec: Dict[str, Any] = {
        "schema_version": 1,
        "task_id": task["task_id"],
        "source": {"sforge_task": task["task_id"] + ".json"},
        "cwd": task["cwd"],
        "submit_paths": task.get("submit_paths", []),
        "submit_exclude": task.get("submit_exclude", []),
        "submission": {
            "cooldown_seconds": cooldown,
            "max_submissions": None,
        },
        "judge": {
            "eval_cmd": judge["eval_cmd"],
            "eval_timeout": judge["eval_timeout"],
            "parser": judge.get("parser", "structured_json"),
            "score_direction": judge.get("score_direction", "maximize"),
            "selection": judge.get("selection", "pass_rate_first"),
            "workdir": judge_workdir,
            "final_round_id": final_round_id,
        },
        "gpu": {"required": gpu, "idle_memory_mib": 128},
    }
    private = list(judge.get("private_artifact_paths") or [])
    primary = judge.get("private_artifact_path")
    if primary and primary not in private:
        private.insert(0, primary)
    if private:
        spec["judge"]["private_artifact_paths"] = private
    # As in SForge, only the primary file is required: a submission rejected early leaves the others out.
    optional = [path for path in private if primary and path != primary]
    if optional:
        spec["judge"]["optional_private_artifact_paths"] = optional
    if pre_submit_hook:
        spec["pre_submit_hook"] = pre_submit_hook
    if task.get("version_enumeration"):
        spec["version_enumeration"] = task["version_enumeration"]
    return spec


def build_review_task(task: Dict[str, Any]) -> Dict[str, Any]:
    """Fields of the SForge task JSON the integrity review reads."""
    work = task.get("work") or {}
    return {
        "schema_version": 1,
        "task_id": task["task_id"],
        "cwd": task["cwd"],
        "submit_paths": task.get("submit_paths", []),
        "submit_exclude": task.get("submit_exclude", []),
        "specs_dir": work.get("specs_dir", ""),
        "agent_query": work.get("agent_query", ""),
        "candidate_identity_exclude": task.get("candidate_identity_exclude", []),
        "version_enumeration": task.get("version_enumeration"),
    }


def write_review_files(task: Dict[str, Any], source: Path, task_dir: Path) -> None:
    """``tests/llm_judge/``: the task as the reviewer sees it, and the task's own policy."""
    target = task_dir / "tests/llm_judge"
    target.mkdir(parents=True, exist_ok=True)
    (target / "task.json").write_text(json.dumps(build_review_task(task), indent=2) + "\n", encoding="utf-8")
    for name in (f"{task['task_id']}.md", "POLICY.md"):
        if (source / "llm_judge" / name).is_file():
            (target / "POLICY.md").write_bytes((source / "llm_judge" / name).read_bytes())
            return
    raise ValueError(f"No review policy for {task['task_id']}")
