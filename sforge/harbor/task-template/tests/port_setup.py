"""Per-task host setup. Never pass host credentials to Work or Judge."""
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys
import tempfile

import prepare_assets as inputs


def host_gpus():
    """The GPU indices nvidia-smi lists, or an empty list when it cannot tell."""
    try:
        listing = subprocess.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
                                 capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return []
    return listing.stdout.split() if listing.returncode == 0 else []


def gpu_settings(ask, plan):
    """One Compose device_id per GPU. Share all or none across the two phases."""
    work, judge, mode = plan["work"], plan["judge"], plan["mode"]
    if mode == "backend":
        return {}
    print(f"Work needs {work} GPU(s) and the Judge {judge}. " + {
        "optional": "Give both the same ones to take turns, or two groups that do not overlap.",
        "shared": "Both use the same ones.",
        "separate": "The two groups must not overlap."}[mode])

    def choose(role, count, defaults):
        raw = ask(f"{role} GPU indices ({count})", ",".join(map(str, defaults)))
        ids = [s.strip() for s in raw.split(",")]
        if len(ids) != count or any(not re.fullmatch(r"0|[1-9][0-9]*", s) for s in ids):
            raise ValueError(f"{role} needs exactly {count} GPU " +
                             ("index, a number such as 0." if count == 1 else "indices, separated by commas."))
        if len(set(ids)) != count:
            raise ValueError(f"{role} has a duplicate GPU index.")
        present = host_gpus()
        missing = [i for i in ids if present and i not in present]
        if missing:
            raise ValueError(f"nvidia-smi lists no GPU {', '.join(missing)} on this host, only {', '.join(present)}.")
        return ids

    w = choose("Work", work, range(work))
    free = [i for i in range(work + judge) if str(i) not in w][:judge]
    j = w if mode == "shared" else choose("Judge", judge, free if mode == "separate" else w)
    if set(w) & set(j) and (mode == "separate" or w != j):
        raise ValueError("The Judge needs GPUs that Work does not use." if mode == "separate" else
                         "Give the Judge the same GPUs as Work in the same order, or GPUs that Work does not use.")
    return {f"INFRATHON_{role}_GPU" + (f"_{i}" if i else ""): v
            for role, group in (("WORK", w), ("JUDGE", j)) for i, v in enumerate(group)}


def run_directory(task, profile):
    root = Path.home() / ".infrathon" / inputs.PORT["launcher"]
    if root.resolve().is_relative_to(task) or root.is_symlink():
        raise ValueError(f"Keep {root} outside the task directory, and do not use a symbolic link.")
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if root.stat().st_uid != os.getuid() or root.stat().st_mode & 0o077:
        raise ValueError(f"Expected a private, user-owned directory (0700) at {root}.")
    return Path(tempfile.mkdtemp(prefix=profile + "-", dir=root))


def oracle_args():
    if inputs.PORT["launcher"] == "miles-opcd" and os.environ.get("INFRATHON_OPCD_REFERENCE"):
        return ["--extra-docker-compose", str(Path("tests/configs/opcd-oracle.yaml").resolve())]
    return []


def opcd_reference(reference):
    path = Path(reference).expanduser().resolve()
    loss = path / "repo/miles/backends/training_utils/loss_hub/opcd.py"
    if (not reference or not loss.is_file() or loss.is_symlink() or not (path / "config").is_dir()
            or not loss.resolve().is_relative_to(path) or not (path / "config").resolve().is_relative_to(path)):
        raise ValueError("INFRATHON_OPCD_REFERENCE must name Infrathon's reference-tree/miles_lab with config/ "
                         "and loss_hub/opcd.py.")
    return path


def start_command(command):
    """Miles, MInference and Concurrent Serving need their own foreground launcher."""
    runner = ("miles_runner" if inputs.PORT.get("pinning_policy") else
              "host_runner" if inputs.PORT.get("host_adapter") else None)
    return [sys.executable, f"tests/{runner}.py", *command] if runner else command


def session(values, folder, filesafe):
    """A secret shared by the two Judges of one run, for the tasks whose Judge keeps checkpoints."""
    if not inputs.PORT.get("private_session"):
        return
    # Never put the cohort secret in the job, dotenv, image or Docker environment.
    context = {}
    if inputs.PORT["launcher"] == "llada-h100":
        import decoder_setup
        context = decoder_setup.prepare(inputs.PORT, values)
    task_id = json.loads((inputs.HERE / "infrathon.json").read_text())["task_id"]
    path = folder / "session.json"
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as stream:
        json.dump({"task": task_id, "context": context, "secret": secrets.token_hex(32)}, stream)
    values["INFRATHON_JUDGE_SESSION"] = filesafe(path)


def settings(ask, filesafe, profile):
    root = inputs.asset_root()
    port = inputs.PORT
    hw = inputs.hardware()
    if not hw:
        hw = inputs.hardware(ask("Hardware (h100-94gb-400w / h100-80gb-700w)"))
    if not hw:
        raise ValueError("Select the hardware for this machine.")
    if (inputs.HERE / "prepare_extra.py").is_file():
        import prepare_extra
        getattr(prepare_extra, "requirements", lambda _: None)(root)
    values = gpu_settings(ask, port["gpus"])
    if port["launcher"] == "concurrent-serving":
        if os.environ.get("INFRATHON_DEDICATED_DOCKER") != "1":
            raise ValueError("This task needs a dedicated Docker host. See \"Notes\" in "
                             "README.md, then set INFRATHON_DEDICATED_DOCKER=1.")
        values["INFRATHON_DEDICATED_DOCKER"] = "1"
        for name in ("INFRATHON_SERVING_ROOT", "KVBENCH_CORPUS_ROOT", "KVBENCH_HIDDEN_BASELINE_PATH",
                     "KVBENCH_PUBLIC_BASELINE_PATH", "KVBENCH_VLLM_BASE_URL"):
            if not os.environ.get(name):
                raise ValueError(f"Set {name} first. See \"Notes\" in README.md.")
            values[name] = os.environ[name] if name.endswith("_URL") else filesafe(
                Path(os.environ[name]).expanduser().resolve(strict=True))
    reference = os.environ.get("INFRATHON_OPCD_REFERENCE")
    if profile == "oracle" and port["launcher"] == "miles-opcd" and reference:
        values["INFRATHON_OPCD_REFERENCE"] = filesafe(opcd_reference(reference))
    elif profile == "oracle" and port["launcher"] == "miles-opcd":
        print("Using the bundled independent OPCD baseline. Set INFRATHON_OPCD_REFERENCE to use an upstream reference directory.")
    values.update(INFRATHON_ASSETS_ROOT=filesafe(root), INFRATHON_HARDWARE=hw,
                  HF_HUB_CACHE=filesafe(inputs.assets.hub_cache().resolve()))
    problems = inputs.assets.check(inputs.TASK, root, hardware=hw)
    source = None
    download = False
    if problems:
        print("\n".join(problems[:3]) + (f"\n... and {len(problems) - 3} more" if len(problems) > 3 else ""))
        print(f"Inputs for this task total ~{port['input_bytes']:,} bytes before cache reuse.")
        print("Enter hf to download, or give the dataset root directory. Public dependencies may still need downloading. Leave empty to stop.")
        answer = ask("HF download / local dataset root")
        if not answer:
            raise ValueError("Run python tests/prepare_assets.py --list first to check the dependencies.")
        download = answer.lower() == "hf"
        if not download:
            source = answer
    inputs.prepare(root, hw, download=download, source=source)
    if port["inputs"]:
        import input_volumes
        input_volumes.provision(port, values)
    return values
