"""Read each task's budget, cooldown, limits and reference from an Infrathon source tree.

The values come from the launch table, the launchers' literal defaults and the
task JSON.  Nothing is executed or sourced, and a value that is missing or
ambiguous is an error, never a guess.
"""
from __future__ import annotations

import json
import re
from pathlib import Path


def read(path):
    return path.read_text(encoding="utf-8")


def data(path):
    return json.loads(read(path))


def one(items, label):
    items = list(items)
    if len(items) != 1:
        raise ValueError(f"Expected one {label}, found {len(items)}")
    return items[0]


def launches(source):
    # The public launch table supplies stable names even for versioned Miles paths.
    rows = {}
    for line in read(source / "launch/README.md").splitlines():
        cells = [c.strip(" `") for c in line.split("|")[1:-1]]
        if len(cells) != 6 or not re.fullmatch(r"[\w-]+/", cells[0]):
            continue
        alias, slug, gpu, _, hours, _ = cells
        if not re.fullmatch(r"[\w-]+", slug) or not re.fullmatch(r"\d+ h", hours):
            continue
        if slug in rows:
            raise ValueError(f"Duplicate launch entry for {slug}")
        rows[slug] = (alias[:-1], gpu, int(hours.split()[0]))
    return rows


def levels(source):
    """Each task's level in the README's task table, for example ``training operator``."""
    row = re.compile(r"^\| \[`([\w.-]+)`\]\(tasks/latest/[^)]*\) \|.*?\| "
                     r"((?:training|inference) (?:operator|module|system)) \|", re.M)
    return dict(row.findall(read(source / "README.md")))


def launcher_defaults(task, launcher, hours):
    """Read known literal defaults. Do not source shell files or guess 300."""
    if (task / "scripts/run_task.py").is_file():
        settings = read(launcher / "codex.env.example")
        cooldown = re.findall(r"^SUBMISSION_COOLDOWN=(\d+)$", settings, re.M)
        budget = re.findall(r"^TASK_TIMEOUT=(\d+)$", settings, re.M)
        origin = "codex.env.example"
    else:
        budget = re.findall(r'^\s*export TASK_TIMEOUT="?(\d+)"?\s*$', read(launcher / "run.sh"), re.M)
        patterns = ("run_fixed_budget.sh", "run_agent.sh", "run_local_v3.sh",
                    "launch_fixed_budget_after_gpu*_idle.sh")
        script = one((p for glob in patterns for p in (task / "scripts").glob(glob)),
                     f"budget script in {task.name}")
        settings = read(script)
        key = one(set(re.findall(r'--submission-cooldown\s+"\$\{(\w+)\}"', settings)),
                  f"manual cooldown binding in {script}")
        origin = f"scripts/{script.name} {key}"
        frozen = 'SUBMISSION_COOLDOWN="${POLICY_SUBMISSION_COOLDOWN}"'
        if key == "SUBMISSION_COOLDOWN" and frozen in settings:
            origin = "workload_policy.json"
            cooldown = [data(task / origin)["interactive"]["cooldown_seconds"]]
        else:
            cooldown = re.findall(rf'^{key}=(?:"\$\{{\w+:-([0-9]+)\}}"|([0-9]+))$', settings, re.M)
            cooldown = [a or b for a, b in cooldown]
    if int(one(budget, "TASK_TIMEOUT")) != hours * 3600:
        raise ValueError(f"Budget conflict between launch table and {launcher.name}")
    seconds = float(one(cooldown, f"manual cooldown from {origin}"))
    if not seconds.is_integer() or seconds < 0:
        raise ValueError(f"Invalid cooldown from {origin}")
    return int(seconds), origin


def reference(task, alias):
    """Report selectors. Paper references may require a different Judge."""
    oracle = task / "oracle"
    forced = any((oracle / name).is_dir() for name in ("forced_judge", "paper_reference/forced_judge"))
    if alias == "standalone-kgrouped-wgrad":
        selector = task / "baseline/FINAL_VERSION"
    elif (oracle / "ADMISSIBLE_VERSION").is_file():
        selector = oracle / "ADMISSIBLE_VERSION"
    elif not forced and (oracle / "FINAL_VERSION").is_file():
        selector = oracle / "FINAL_VERSION"
    else:
        dirs = [d for d in ("host_reference", "reference", "baseline", "oracle") if (task / d).is_dir()]
        return {"inspect": dirs, "forced_judge": forced}
    version = int(read(selector).strip())
    if not 1 <= version <= 999:
        raise ValueError(f"Invalid selector in {selector}")
    info = {"selector": selector.relative_to(task).as_posix(), "version": version, "forced_judge": forced}
    if alias.startswith("standalone-") or alias == "lmcache-kv-transfer":
        ext = "cu" if alias == "lmcache-kv-transfer" else "py"
        candidate = selector.parent / f"candidates/kernel_v{version:03d}/submission.{ext}"
        if not candidate.is_file():
            raise ValueError(f"Missing reference candidate {candidate}")
        info["candidate"] = candidate.relative_to(task).as_posix()
    return info


def inspect(task, launch, level):
    alias, gpu, hours = launch
    launcher = task.parents[2] / "launch" / alias
    cooldown, origin = launcher_defaults(task, launcher, hours)
    path = one((task / "tasks").glob("*.json"), f"task JSON in {task.name}")
    raw = data(path)
    judge = raw["judge"]
    manifest = data(task / "assets/manifest.json")
    if manifest["task_directory"] != task.name or path.stem != raw["task_id"]:
        raise ValueError(f"Task identity mismatch for {task.name}")
    policy = task / "llm_judge" / f"{path.stem}.md"
    if not policy.is_file():
        policy = task / "llm_judge/POLICY.md"
    if not policy.is_file():
        raise ValueError(f"No review policy for {task.name}")
    workfile = read(task / "images/work/Dockerfile")
    judgefile = read(task / "images/judge/Dockerfile")
    workdirs = re.findall(r"^WORKDIR\s+(/\S+)", judgefile, re.M)
    hook = raw["cwd"].rstrip("/") + "/.sforge/prepare_submit.sh"
    mapped = {"eval_cmd", "eval_timeout", "parser", "selection", "score_direction",
              "private_artifact_path", "private_artifact_paths", "cpu_limit", "mem_limit", "image_tag"}
    row = {
        "task": task.name, "launcher": alias, "task_id": path.stem, "budget_hours": hours, "level": level,
        "gpu_layout_upstream": gpu, "eval_timeout": judge["eval_timeout"],
        "cooldown": cooldown, "cooldown_source": origin, "direction": judge["score_direction"],
        "selection": judge["selection"], "parser": judge["parser"],
        "limits": {role: {k: raw[role][k] for k in ("cpu_limit", "mem_limit")}
                   for role in ("work", "judge")},
        "cwd": raw["cwd"], "judge_workdir": workdirs[-1] if workdirs else None,
        "pre_submit_hook": hook if hook in workfile else None,
        "submit_paths": raw["submit_paths"], "submit_exclude": raw["submit_exclude"],
        "policy": policy.relative_to(task).as_posix(),
        "reference": reference(task, alias), "work_sudo": "NOPASSWD" in workfile,
        "unmapped_judge_keys": sorted(set(judge) - mapped),
        "assets": [{k: asset[k] for k in ("consumer", "path", "size", "sha256") if k in asset}
                   for asset in manifest["assets"]],
    }
    return row


def inventory(source, task=None):
    """One record per task under ``tasks/latest``, read from the source tree only."""
    source = Path(source).resolve()
    catalog = launches(source)
    tasks = sorted(p for p in (source / "tasks/latest").iterdir()
                   if p.is_dir() and not p.name.startswith("."))
    if task:
        tasks = [one((p for p in tasks if task in (p.name, catalog.get(p.name, (None,))[0])),
                     f"match for {task}")]
    elif not tasks or {p.name for p in tasks} != set(catalog):
        raise ValueError("launch/README.md and tasks/latest disagree. Inspect source layout.")
    level = levels(source)
    return [inspect(folder, catalog[folder.name], level[folder.name]) for folder in tasks]
