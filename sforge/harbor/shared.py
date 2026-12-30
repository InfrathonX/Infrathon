"""Files every exported task carries.

A Harbor task has to build from its own directory, so each one gets a copy of

* the host-side scripts and job files of ``task-template/`` (``tests/``);
* the in-container runtime, ``runtime/infrathon_runtime``: the Judge sidecar,
  final verifier and reviewer daemon in ``tests/_infrathon/``, the submit client
  and the Work guard in ``environment/_infrathon/``;
* the SForge integrity review (``sforge/harness/llm_judge``, unchanged) and the
  few stand-in modules under ``runtime/review`` it needs outside the SForge host;
* the licences.

``source`` is always the Infrathon tree the task is exported from: the review
code, the asset script and the licences are read from it, never from the
running package.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Dict

import yaml

from .ports import assets

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / "task-template"
EXTRAS = HERE / "ports/extras"
RUNTIME = HERE / "runtime/infrathon_runtime"
REVIEW = HERE / "runtime/review"
JUDGE_MODULES = ["__init__.py", "spec.py", "archive.py", "grading.py", "reset.py", "gpu.py",
                 "pause.py", "evaluate.py", "server.py", "drain.py", "final.py", "run.py",
                 "transport.py", "review_gate.py", "review_web.py", "reviewer.py"]
# Copied as they are. ports/layout.py renders the other template files.
HOST_FILES = ["tests/setup_run.py", "tests/port_setup.py", "tests/prepare_assets.py",
              "tests/check_oracle.py", "tests/check_interactive_report.py",
              "tests/configs/codex.yaml", "tests/configs/claude-code.yaml",
              "tests/configs/llm-judge.yaml", "tests/configs/pause-work.yaml"]


def review_files(source: Path) -> Dict[Path, bytes]:
    """Everything that goes into the reviewer image, keyed by its path there.

    ``runtime/review/UPSTREAM.json`` lists the SForge files the review uses and
    a SHA-256 for each.  They are read from ``source`` and must match, so a
    verdict keeps meaning what it means on the SForge host.
    """
    files = {
        path.relative_to(REVIEW): path.read_bytes() for path in sorted(REVIEW.rglob("*"))
        if path.is_file() and "__pycache__" not in path.parts
    }
    recorded = json.loads((REVIEW / "UPSTREAM.json").read_text(encoding="utf-8"))["files"]
    for name, digest in recorded.items():
        payload = (source / name).read_bytes()
        if hashlib.sha256(payload).hexdigest() != digest:
            raise ValueError(f"{name} differs from the version recorded in "
                             "sforge/harbor/runtime/review/UPSTREAM.json")
        files[Path(name)] = payload
    return files


def client_config(spec: Dict) -> Dict:
    return {
        "task_id": spec["task_id"],
        "cwd": spec["cwd"],
        "submit_paths": spec.get("submit_paths", []),
        "submit_exclude": spec.get("submit_exclude", []),
        "pre_submit_hook": spec.get("pre_submit_hook"),
        "inbox": "/infrathon/inbox",
        "outbox": "/infrathon/outbox",
        # One evaluation, an integrity review in front of it (30 minutes by
        # default) and some margin.
        "max_wait_seconds": int(spec["judge"]["eval_timeout"]) + 1800 + 900,
    }


def extras(port: Dict) -> Dict[str, str]:
    """Helpers only some tasks need: {path in the task: file in ``ports/extras``}."""
    launcher, adapter = port["launcher"], port.get("host_adapter")
    files = {}
    if port.get("inputs"):
        files["tests/input_volumes.py"] = "input_volumes.py"
    if port.get("private_session"):
        files["tests/judge_start.py"] = "judge_start.py"
    if port.get("pinning_policy"):
        files["tests/miles_runner.py"] = "miles_runner.py"
        files["environment/wait_for_pinning.py"] = files["tests/wait_for_pinning.py"] = "wait_for_pinning.py"
    if launcher == "llada-h100":
        files["tests/decoder_setup.py"] = "decoder_setup.py"
    if launcher in ("kvzip-kv-scoring", "kvpress-kv-eviction-scratch"):
        files["tests/prepare_extra.py"] = "kv_inputs.py"
    if launcher == "quant-videogen":
        files["tests/prepare_extra.py"] = "quant_inputs.py"
    if adapter:
        files["tests/host_runner.py"] = "host_runner.py"
        files["tests/host_adapter.py"] = {"minference-v3": "minference.py", "concurrent-serving": "serving.py"}[adapter]
    if adapter == "concurrent-serving":
        files["environment/kvbench_bridge.py"] = "kvbench_bridge.py"
        files["tests/serving_check.py"] = "serving_check.py"
        files["tests/serving_build.py"] = "serving_build.py"
    return files


def notices(launcher):
    """Files of the package that come from other projects, with the notices their licenses require."""
    data = yaml.safe_load((HERE / "ports/third_party.yaml").read_text(encoding="utf-8"))
    rows = data["tasks"].get(launcher, [])
    if not rows:
        return "# Third-party notices\n\nThis package contains no third-party code besides what `sforge/NOTICE` names.\n"
    text = ("# Third-party notices\n\nThese files are copied or adapted from other projects and keep those projects' "
            "licenses. They were\nmodified for this task unless noted otherwise.\n")
    for row in rows:
        if "text" in row:
            text += f"\n- `{row['files']}`\n  {row['text']}\n"
            continue
        origin = data["projects"][row["project"]]
        text += (f"\n- `{row['files']}`\n  from [{row['project']}](https://github.com/{row['project']}) at `{origin['commit']}`"
                 f"{', ' + row['note'] if row.get('note') else ''}.\n  {origin['license']}. {origin.get('copyright', '')}".rstrip() + "\n")
    used = {data["projects"][row["project"]]["license"] for row in rows if "project" in row}
    if "Apache License 2.0" in used:
        text += "\nThe text of the Apache License 2.0 is in [`sforge/LICENSE`](sforge/LICENSE).\n"
    if "MIT License" in used:
        text += f"\nMIT License, for the projects marked so above with their copyright lines:\n\n```text\n{data['mit'].strip()}\n```\n"
    return text


def shared_files(task_dir: Path, source: Path) -> Dict[str, bytes]:
    """The shared content of one task directory, keyed by path inside it."""
    spec = json.loads((task_dir / "tests/infrathon.json").read_text(encoding="utf-8"))
    port = json.loads((task_dir / "tests/port.json").read_text(encoding="utf-8"))
    files = {name: (TEMPLATE / name).read_bytes() for name in HOST_FILES}
    files["tests/upstream_assets.py"] = assets.helper(source)
    for name, origin in extras(port).items():
        files[name] = (EXTRAS / origin).read_bytes()
    modules = JUDGE_MODULES + (["dispatch.py"] if spec["judge"].get("host_adapter") else [])
    for name in modules:
        files["tests/_infrathon/infrathon_runtime/" + name] = (RUNTIME / name).read_bytes()
    for relative, payload in review_files(source).items():
        files[f"tests/_infrathon/review/{relative.as_posix()}"] = payload
    files["environment/_infrathon/sforge-submit"] = (RUNTIME / "client.py").read_bytes()
    for name in ("work_guard.py", "pidfd.c"):
        files["environment/_infrathon/" + name] = (RUNTIME / name).read_bytes()
    client = (json.dumps(client_config(spec), indent=2) + "\n").encode()
    files["environment/_infrathon/client.json"] = client
    # Harbor archives give every file mtime=0. With shared BuildKit workers,
    # equal-sized inputs at the same relative name can be mistaken for one
    # another. Give Docker task-specific paths, even after a directory rename.
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]+", spec["task_id"]):
        raise ValueError("Unsafe task ID for the Docker build context")
    scope = f"_infrathon/tasks/{spec['task_id']}/"
    files["environment/" + scope + "client.json"] = client
    for name in ("infrathon.json", "llm_judge/task.json", "llm_judge/POLICY.md"):
        files["tests/" + scope + name] = (task_dir / "tests" / name).read_bytes()
    for name, origin in (("Infrathon-LICENSE", "LICENSE"), ("sforge/LICENSE", "sforge/LICENSE"),
                         ("sforge/NOTICE", "sforge/NOTICE")):
        files["tests/licenses/" + name] = (source / origin).read_bytes()
    files["tests/licenses/THIRD_PARTY_NOTICES.md"] = notices(port["launcher"]).encode()
    files["environment/licenses/Infrathon-LICENSE"] = (source / "LICENSE").read_bytes()
    return files


def install(task_dir: Path, source: Path) -> None:
    for name, content in shared_files(task_dir, source).items():
        path = task_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        path.chmod(0o755 if name == "environment/_infrathon/sforge-submit" else 0o644)
