"""Export Infrathon tasks as self-contained Harbor task directories.

Every task under ``tasks/latest`` becomes one directory Harbor can run or
publish.  The task's own evaluation code is copied unchanged; what is added is
the Compose and image layout Harbor expects and the small runtime under
``sforge/harbor/runtime`` that stands in for the SForge host inside the
containers.

    sforge-harbor export --out DIR [--task NAME ...]

The sources are read from the Infrathon release pinned in ``RELEASE``, taken
from this checkout's git history, so an export does not depend on local edits
to ``tasks/latest``.
"""
from __future__ import annotations

import atexit
import functools
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import tempfile

from .dataset import NAME, write_dataset
from .inventory import inventory
from .metadata import build_spec, instruction, write_review_files
from .ports import llada, profiles
from .ports.guide import describe, texts
from .ports.layout import ORGANIZATION, compose, dockerfiles, put_json, toml, write
from .ports.solutions import install_solution
from .shared import EXTRAS, HERE, install

RELEASE = "d5594fa2b261592c3fa5ce3878d084495c5d608b"
HW = "h100-94gb-400w"
MILES_GPU_PROFILE = "778492282e7c6f325263861befb465b74dc024dba0b44405d8da7a950646252d"
# Judge settings beyond the common ones (metadata.build_spec) and the tasks they belong to.
JUDGE_FIELDS = {
    "minference-v3": ("private_bootstrap",),
    "concurrent-serving": ("public_eval_cmd", "public_eval_timeout", "public_private_artifact_path", "rescale"),
}


def miles_profile(raw):
    """Keep the upstream admission rules. Handle a failed machine-wide topology query."""
    if hashlib.sha256(raw).hexdigest() != MILES_GPU_PROFILE:
        raise ValueError("Miles admission changed upstream. Recheck the NVLink fallback.")
    text = raw.decode()
    line, = [s for s in text.splitlines() if '["nvidia-smi", "topo", "-m"]' in s]
    return text.replace(line, """    # Harbor fallback for a failed whole-host query, e.g. a third GPU is offline.
    try:
    """ + line.replace("text=True", "text=True, timeout=15") + """
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        from miles_common.direct_nvlink import verify
        return verify(a, b)""")


def protected(src, dst):
    """Keep public source mirrors of the files enumerated by operator Judge manifests."""
    manifest = src / "images/judge/protected_hashes.txt"
    if not manifest.is_file():
        return 0
    files = {}
    for line in manifest.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        match = re.fullmatch(r"([a-f0-9]{64})\s+(judge|worker):([\w.-]+)", line)
        if not match:
            return 0
        sha, role, name = match.groups()
        old, new = ("runtime", "task_runtime") if role == "worker" else ("images/judge", "judge")
        source = src / old / name
        if not source.is_file():
            return 0
        if source.is_symlink() or hashlib.sha256(source.read_bytes()).hexdigest() != sha:
            raise ValueError(f"Changed protected source {source}")
        files[source] = dst / "tests" / new / name
    files[manifest] = dst / "tests/judge/protected_hashes.txt"
    for old, new in files.items():
        new.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(old, new)
    return len(files) - 1


def prepare_helpers(src, dst, alias):
    """Only public host-side materializers and their direct runtime imports."""
    tests = dst / "tests"
    if alias == "minference-v3":
        for name in ("scripts/bootstrap/bootstrap.py", "scripts/external_assets_on_demand_v3.py",
                     "images/judge/protected_hashes.txt", "qualification/external-assets-contract.json",
                     "qualification/numerical_policy.json"):
            dest = tests / "host" / src.name / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src / name, dest)
        harness = tests / "host/sforge/harness"
        write(harness.parent / "__init__.py", "")
        write(harness / "__init__.py", "")
        for name in ("minference_kernel_bootstrap.py", "private_judge_bootstrap.py",
                     "minference_runtime_binding_v3.py"):
            shutil.copyfile(src.parents[2] / "sforge/harness" / name, harness / name)
    if alias == "concurrent-serving":
        # Keep the validated path, baseline and mount functions. The original
        # entry point also monkeypatches SForge and starts its own agent.
        entry = (src / "scripts/sforge_runtime_entry.py").read_text()
        contract = (entry[:entry.index("from sforge.harness")] +
                    'MIGRATION_ROOT = Path(os.environ["SFORGE_KVBENCH_MIGRATION_ROOT"])\n' +
                    entry[entry.index("NETWORK_ENV ="):entry.index("def _stable_stat_tuple")] +
                    entry[entry.index("def is_judge_container"):entry.index("def isolated_create_container")])
        compile(contract, "serving_contract.py", "exec")
        write(tests / "serving_contract.py", contract)
        # Both the operator checks and the two runners use the exported sources.
        # Pin the host helpers before importing any code from the companion tree.
        sources = [p for p in (src / "runtime/frozen").rglob("*") if p.is_file()]
        sources.extend(src / name for name in (
            "scripts/preflight.py", "scripts/stage_swebench_corpus.py", "scripts/run_public_candidate.py",
            "images/work/RUNTIME_CONTRACT.json", "images/backend/Dockerfile",
            "corpus/swebench-lite-300-source.json", "corpus/swebench-heterogeneous-192-selection.json",
        ))
        put_json(tests / "serving_files.json", {
            str(p.relative_to(src)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(sources)})
        env = dst / "environment"
        shutil.copyfile(src / "scripts/restricted_connect_proxy.py", env / "restricted_connect_proxy.py")
        contract = json.loads((src / "images/work/RUN_BUDGET.json").read_text())
        contract.update(source="formal-runner-environment", agent_timeout_seconds=86400,
                        submission_cooldown_seconds=300)
        put_json(env / "RUN_BUDGET.json", contract)
    if alias.startswith(("kvpress-", "kvzip-")):
        files = ["scripts/prepare_items.py"]
        if alias == "kvzip-kv-scoring":
            files.extend(("runtime/kv_scoring_runtime.py", "scripts/prepare_oracle_assets.py",
                          "scripts/prepare_released_weights_fingerprint.py", "images/judge/released_weights_gate.py"))
        else:
            files.append("runtime/kv_eviction_runtime.py")
        for name in files:
            path = tests / "materialize" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src / name, path)
    if alias == "quant-videogen":
        # Reuse the original Python plan verbatim, with the same task limits
        # and pinned release the upstream six-device launcher consumes.
        body = (src / "scripts/lib.sh").read_text().split("judge_plan() {", 1)[1]
        body = body.split("<<'PY'\n", 1)[1].split("\nPY\n", 1)[0]
        write(tests / "judge_plan.py", body)
        original = json.loads(next((src / "tasks").glob("*.json")).read_text())["judge"]
        put_json(tests / "plan_limits.json", {"judge": {k: original[k] for k in ("cpu_limit", "mem_limit")}})
    if alias == "miles-opcd":
        write(tests / "configs/opcd-oracle.yaml", '''services:
  main:
    volumes:
      - type: bind
        source: "${INFRATHON_OPCD_REFERENCE:?Set the upstream reference-tree/miles_lab path}"
        target: /opt/opcd-reference
        read_only: true
        bind:
          create_host_path: false
''')
    if alias.startswith("miles-"):
        host = tests / "host"
        for package in ("sforge", "sforge/harness", "miles_common"):
            write(host / package / "__init__.py", "")
        root = src.parents[2]
        for name in ("cpu_affinity.py", "host_topology.py"):
            shutil.copyfile(root / "sforge/harness" / name, host / "sforge/harness" / name)
        common = root / "scripts/miles_common"
        shutil.copyfile(common / "cpu_pinning.py", host / "miles_common/cpu_pinning.py")
        write(host / "miles_common/gpu_profile.py", miles_profile((common / "gpu_profile.py").read_bytes()))
        shutil.copyfile(EXTRAS / "direct_nvlink.py", host / "miles_common/direct_nvlink.py")


def build(src, dst, row):
    alias = row["launcher"]
    profiles.apply_launcher(row)
    task = src / "tasks" / (row["task_id"] + ".json")
    raw = json.loads(task.read_text())
    release = json.loads((src / "images/published.json").read_text())
    selected = release["hardware"][HW]
    for pair in release["hardware"].values():
        for role in ("work", "judge_public"):
            if pair[role] != selected[role] or not re.fullmatch("sha256:[0-9a-f]{64}", pair[role]):
                raise ValueError(f"Review per-hardware image selection for {alias}")
    manifest = profiles.inputs(src, alias)
    sizes = {hw: sum(item.get("size", 0) for item in manifest["assets"]
                     if not item["path"].startswith("hw/") or item["path"].startswith("hw/" + hw + "/"))
             for hw in release["hardware"]}
    port = dict(slug=src.name, launcher=alias, upstream=RELEASE,
                task_spec_sha256=hashlib.sha256(task.read_bytes()).hexdigest(),
                title=(src / "README.md").read_text().splitlines()[0].strip("# "),
                budget_hours=row["budget_hours"], score_unit=texts()["tasks"][alias]["unit"],
                phase=row["level"].split()[0], category=row["level"].split()[1],
                topology=row["gpu_layout_upstream"], gpus=profiles.gpu_plan(alias),
                work_image="infrathon/infrathon@" + selected["work"],
                judge_image="infrathon/infrathon@" + selected["judge_public"],
                image_source_digest=release["source_digest"],
                input_bytes=max(sizes.values()), by_hardware=any(
                    p["path"].startswith("hw/") for p in manifest["assets"]))
    fields = JUDGE_FIELDS.get(alias, ())
    if set(row["unmapped_judge_keys"]) != set(fields):
        raise ValueError(f"{alias} has Judge settings without a Harbor counterpart: {row['unmapped_judge_keys']}")
    spec = build_spec(raw, cooldown=row["cooldown"], judge_workdir=row["judge_workdir"] or row["cwd"],
                      final_round_id="final-1" if alias == "minference-v3" else "manual-1",
                      gpu=bool(port["gpus"]["judge"]), pre_submit_hook=row["pre_submit_hook"])
    if alias in ("llada-h100", "eagle3-spec-decode"):
        port["private_session"] = True
        if alias == "llada-h100":
            spec["judge"]["reset_cmd"] = "install -d -m 0700 /logs/verifier/checkpoints"
    if fields:
        port["host_adapter"] = spec["judge"]["host_adapter"] = alias
        spec["judge"].update((field, raw["judge"][field]) for field in fields)
    spec["judge"]["eval_timeout"] = row["eval_timeout"]
    if alias.startswith("miles-"):
        port["by_hardware"] = True
        port["pinning_policy"] = {}
        for file in sorted((src / "runtime").glob("qualification*.json")):
            record = json.loads(file.read_text())
            port["pinning_policy"][record["execution_profile_id"]] = record["cpu_pinning"]["policy_id"]
        put_json(dst / "tests/device_profiles.json",
                 {"portable": {"execution_profiles": raw["portable"]["execution_profiles"]}})
        spec["judge"]["reset_cmd"] = ("find /scratch -xdev -mindepth 1 -delete && "
                                     "install -d -m 1777 /scratch/tmp")
    if row["direction"] == "minimize":
        spec["judge"]["invalid_reward"] = 1e30
    write_review_files(raw, src, dst)
    put_json(dst / "tests/infrathon.json", spec)
    put_json(dst / "tests/assets_manifest.json", manifest)
    if alias == "llada-h100":
        port["provenance"] = llada.install(src, dst / "tests")
    write(dst / "instruction.md", instruction(raw, row["cooldown"], src.parents[2], texts()["tasks"][alias].get("prompt", ())))
    write(dst / "task.toml", toml(port, row, texts()["tasks"][alias]["description"]))
    compose(src, dst, port, row, manifest)
    dockerfiles(src, dst, port, row, manifest)
    prepare_helpers(src, dst, alias)
    port["protected_sources"] = protected(src, dst)
    port["oracle"] = install_solution(src, dst, row)
    put_json(dst / "tests/port.json", port)
    install(dst, src.parents[2])
    write(dst / "README.md", describe(src, dst, port, row))


def pinned_source():
    """Export RELEASE from this checkout's history into a directory removed at exit."""
    return _extract(HERE, RELEASE)


@functools.lru_cache(maxsize=None)
def _extract(checkout, release):
    top = subprocess.run(["git", "-C", checkout, "rev-parse", "--show-toplevel"], capture_output=True, text=True)
    repo = top.stdout.strip()
    if top.returncode:
        raise ValueError(f"Cannot read this checkout with git: {top.stderr.strip()} Pass --source instead.")
    if subprocess.run(["git", "-C", repo, "cat-file", "-e", release + "^{commit}"],
                                        capture_output=True).returncode:
        raise ValueError(f"Infrathon {release} is not in this checkout's history. Fetch it, or pass --source.")
    tmp = tempfile.TemporaryDirectory(prefix="infrathon-release-")
    atexit.register(tmp.cleanup)
    with tempfile.TemporaryFile() as stream:
        subprocess.run(["git", "-C", repo, "archive", "--format=tar", release], check=True, stdout=stream)
        stream.seek(0)
        with tarfile.open(fileobj=stream, mode="r:") as archive:
            # The archive is git's own; older 3.10 and 3.11 patch releases have no extraction filters.
            archive.extractall(tmp.name, **({"filter": "data"} if hasattr(tarfile, "data_filter") else {}))
    return Path(tmp.name)


def managed(folder):
    """Whether an existing directory is one this exporter wrote."""
    return (folder / "tests/port.json").is_file()


def update(new, target, check):
    """Copy a file when it differs. Returns what differed, if anything."""
    if target.is_symlink():
        raise ValueError(f"Refusing symlink at {target}")
    same = target.is_file() and new.read_bytes() == target.read_bytes()
    if same and new.stat().st_mode & 0o111 == target.stat().st_mode & 0o111:
        return None
    if not check:
        target.parent.mkdir(exist_ok=True, parents=True)
        shutil.copy(new, target)
    return "executable bits differ: " if same else ""


def export(out, tasks=(), source=None, check=False):
    """Write the selected tasks under ``out``, or all 25 and the dataset that lists them.

    Returns the number of tasks and the paths that changed.  With ``check``
    nothing is written and the paths are the ones that differ.
    """
    out = Path(out).resolve()
    source = Path(source).resolve() if source else pinned_source()
    if (source / ".git").exists():
        rev = subprocess.check_output(["git", "-C", source, "rev-parse", "HEAD"], text=True).strip()
        if rev != RELEASE:
            raise ValueError(f"Expected {RELEASE}, found {rev}. Use git archive to export the pinned tree.")
    rows = inventory(source)
    if not tasks and len({r["task"] for r in rows}) != 25:
        raise ValueError("Expected all 25 tasks in the pinned release. Use --task to select individual tasks.")
    missing = set(tasks) - {v for r in rows for v in (r["task"], r["launcher"])}
    if missing:
        raise ValueError(f"Unknown task(s): {sorted(missing)}")
    rows = [r for r in rows if not tasks or {r["launcher"], r["task"]}.intersection(tasks)]
    changes = []
    with tempfile.TemporaryDirectory(prefix="infrathon-harbor-") as tmp:
        tmp = Path(tmp)
        for row in rows:
            build(source / "tasks/latest" / row["task"], tmp / row["task"], row)
        if not tasks:
            write_dataset(tmp, rows, source, RELEASE)
            manifest = out / "dataset.toml"
            ours = manifest.is_file() and f'name = "{ORGANIZATION}/{NAME}"' in manifest.read_text(encoding="utf-8")
            for name in ("README.md", "LICENSE", "dataset.toml"):
                if not ours and (out / name).exists():
                    raise ValueError(f"Refusing to overwrite {out / name}")
            # `harbor publish` uploads every task directory it finds, also one of an earlier release.
            changes += [f"unexpected file: {path.parent.name}/task.toml" for path in sorted(out.glob("*/task.toml"))
                        if path.parent.name not in {r["task"] for r in rows}]
        for row in rows:
            folder, target = tmp / row["task"], out / row["task"]
            if target.is_symlink():
                raise ValueError(f"Refusing symlink at {target}")
            if target.exists() and not managed(target):
                raise ValueError(f"Refusing to overwrite an unmanaged task at {target}")
            # Do not silently leave stale code or local inputs in a distributable
            # directory. Never delete a user's files on regeneration.
            for subdir in ("tests", "environment", "solution"):
                existing = target / subdir
                if existing.is_symlink():
                    raise ValueError(f"Refusing symlink at {existing}")
                for path in existing.rglob("*"):
                    if "__pycache__" in path.parts or path.suffix == ".pyc":
                        continue
                    if path.is_symlink():
                        raise ValueError(f"Refusing symlink at {path}")
                    if path.is_file() and not (folder / path.relative_to(target)).is_file():
                        changes.append("unexpected file: " + str(path.relative_to(out)))
        for new in sorted(p for p in tmp.rglob("*") if p.is_file()):
            relative = new.relative_to(tmp)
            difference = update(new, out / relative, check)
            if difference is not None:
                changes.append(difference + str(relative))
    return len(rows), changes
