"""Launch the released KVBench operator on a dedicated local Docker host."""
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import re
import stat
import tempfile
import uuid

from host_runner import SPEC, CleanupError, bind, docker, pinned_image
from serving_check import check_operator, runtime_sources

PROJECT = "kvbench-qwen36-swe192-v2-1-gpu67-validation"
OWNER = "gpu67-v2-2-candidate-only"
LABEL = "ai.openai.harbor-kv.gpu67-v2-1-owner"
PROJECT_LABEL = "com.docker.compose.project"
NETWORK_LABEL = "com.docker.compose.network"
SANDBOX_LABEL = "org.harbor-kv-scheduler.swe-sandbox"
SANDBOX_OWNER = "qwen36-swe192-v2-1-gpu67-validation"
MEASUREMENT_LOCK = "benchmark-measurement.lock"


def require_dedicated(values):
    if values.get("INFRATHON_DEDICATED_DOCKER") != "1":
        raise ValueError("KVBench needs a dedicated local Docker host. See \"Notes\" in README.md.")
    if (values.get("DOCKER_HOST", "unix:///var/run/docker.sock") != "unix:///var/run/docker.sock"
            or values.get("DOCKER_CONTEXT", "default") != "default"):
        raise ValueError("This task requires the local /var/run/docker.sock daemon")


def freeze_baselines(contract, directory):
    # The original launcher takes one private snapshot for the entire trial.
    # Keep the exact same bytes for public debug, submissions and the final.
    for key in (contract.PUBLIC_BASELINE_ENV, contract.HIDDEN_BASELINE_ENV):
        source = contract._configured_file(key)
        target = directory / (key + ".json")
        with source.open("rb") as src, target.open("xb") as dst:
            size = os.fstat(src.fileno()).st_size
            if not 0 < size <= 128 * 1024 * 1024:
                raise ValueError(f"Unexpected {key} size")
            remaining = size
            while remaining:
                block = src.read(min(remaining, 1024 * 1024))
                if not block:
                    raise ValueError(f"{key} changed during staging")
                dst.write(block)
                remaining -= len(block)
            if src.read(1):
                raise ValueError(f"{key} changed during staging")
        target.chmod(0o400)
        os.environ[key] = str(target)


def resources(kind):
    args = ["ps", "-aq", "--no-trunc"] if kind == "container" else ["network", "ls", "-q", "--no-trunc"]
    label = f"{PROJECT_LABEL}={PROJECT}"
    if kind == "sandbox":
        args = ["ps", "-aq", "--no-trunc"]
        label = f"{SANDBOX_LABEL}.owner={SANDBOX_OWNER}"
    ids = docker(*args, "--filter", "label=" + label).stdout.decode().split()
    if any(not re.fullmatch("[0-9a-f]{64}", item) for item in ids):
        raise CleanupError("Unexpected KVBench resource ID")
    return ids


def ensure_clean():
    if resources("container") or resources("sandbox") or resources("network"):
        raise CleanupError(f"Stop the existing {PROJECT} stack and its SWE sandboxes before retrying.")


def owned(kind, resource, entry):
    if entry.get("Id") != resource:
        return False
    if kind == "network":
        labels = entry.get("Labels") or {}
        network = labels.get(NETWORK_LABEL)
        # Only front has the candidate owner label in the frozen Compose overlay.
        # backend-egress is created by the base Compose file without this label.
        return (labels.get(PROJECT_LABEL) == PROJECT and entry.get("Name") == f"{PROJECT}_{network}"
                and ((network == "front" and labels.get(LABEL) == OWNER)
                     or (network == "backend-egress" and LABEL not in labels)))
    labels = entry.get("Config", {}).get("Labels") or {}
    if kind == "sandbox":
        sid = labels.get(SANDBOX_LABEL + ".id", "")
        return (labels.get(SANDBOX_LABEL + ".owner") == SANDBOX_OWNER
                and labels.get(SANDBOX_LABEL) == "true" and bool(re.fullmatch("[a-f0-9]{32}", sid))
                and entry.get("Name") == "/harbor-kv-swe-" + sid)
    return kind == "container" and labels.get(PROJECT_LABEL) == PROJECT and labels.get(LABEL) == OWNER


def reconcile():
    # The original runner cleans up on normal completion. After a lost Docker exec,
    # remove only verified resources of the exact dedicated candidate project.
    # Stop the worker before enumerating the standalone sandboxes it spawned.
    # Preserve named volumes like the upstream 'docker compose down'.
    for kind in ("container", "sandbox", "network"):
        command = "network" if kind == "network" else "container"
        for resource in resources(kind):
            inspected = docker(command, "inspect", resource, check=False)
            # The upstream worker creates auto-remove containers.
            if inspected.returncode and resource not in resources(kind):
                continue
            inspected.check_returncode()
            entry, = json.loads(inspected.stdout)
            if not owned(kind, resource, entry):
                raise CleanupError("Cannot verify ownership of nested KVBench resources")
            extra = ["-f", "-v"] if command == "container" else []
            removed = docker(command, "rm", *extra, resource, check=False)
            if removed.returncode and resource in resources(kind):
                raise CleanupError("Cannot remove a verified nested KVBench resource")
    ensure_clean()


def acquire(root, name):
    """Use the same leases as SForge. Create the measurement file as the host user."""
    info = root.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != 0o700:
        raise ValueError("KVBench needs a user-owned lock directory with mode 0700")
    fd = os.open(root / name, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    try:
        info = os.fstat(fd)
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_nlink != 1
                or stat.S_IMODE(info.st_mode) != 0o600):
            raise ValueError(f"Expected a user-owned regular file with mode 0600 for {name}")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return os.fdopen(fd, "r+b")
    except BaseException:
        os.close(fd)
        raise


class Adapter:
    def __init__(self, values, assets, port):
        require_dedicated(values)
        context = docker("context", "show").stdout.decode().strip()
        if context != "default":
            raise ValueError("Select the default local Docker context")
        path = Path(values["INFRATHON_SERVING_ROOT"]).resolve(strict=True)
        if path.name != port["slug"]:
            raise ValueError("Expected the original task root under tasks/latest")
        operator, stage = runtime_sources(path)
        for key in ("KVBENCH_CORPUS_ROOT", "KVBENCH_HIDDEN_BASELINE_PATH", "KVBENCH_PUBLIC_BASELINE_PATH",
                    "KVBENCH_VLLM_BASE_URL"):
            if not values.get(key):
                raise ValueError(f"Set {key} first. See \"Notes\" in README.md.")
            os.environ[key] = values[key]
        os.environ.update(SFORGE_KVBENCH_NONCE_SOURCE=str(assets / "judge/nonce_source.txt"),
                          SFORGE_KVBENCH_MIGRATION_ROOT=str(path),
                          SFORGE_KVBENCH_EVAL_ROOT=str(assets / ".harbor-evals"))
        import serving_contract as contract
        self.c = contract
        contract._validate_judge_host_contract()
        self.lock = acquire(contract.HOST_LOCK_ROOT, "harbor-trial.lock")
        self.formal_lock = acquire(contract.HOST_LOCK_ROOT, "mlsysforge-v24-formal-run.lock")
        with acquire(contract.HOST_LOCK_ROOT, MEASUREMENT_LOCK):
            ensure_clean()
            self.baselines = tempfile.TemporaryDirectory(dir=assets, prefix=".direct-")
            freeze_baselines(contract, Path(self.baselines.name))
            check_operator(contract, operator, stage)
            os.environ["KVBENCH_PUBLIC_DIRECT_RATE"] = format(contract._configured_public_direct_rate(), ".17g")
        self.image = pinned_image(port["judge_image"])

    @contextmanager
    def plan(self, request, directory):
        c = self.c
        with acquire(c.HOST_LOCK_ROOT, MEASUREMENT_LOCK):
            ensure_clean()
        name = "harbor.judge." + SPEC["task_id"] + "." + uuid.uuid4().hex
        scratch = c._prepare_judge_scratch(name)
        try:
            options = ["--runtime", "runc", "--cpus", "4", "--memory", "8g",
                       "--label", "mlsysforge.kvbench.role=trusted-judge"]
            mounts = c.mount_plan(name)
            if len(mounts) != 9:
                raise ValueError("Incomplete or overlapping Judge mount sources")
            for source, mount in mounts.items():
                options += bind(source, mount["bind"], writable=mount["mode"] == "rw")
            env = {
                "KVBENCH_HOST_EVAL_DIR": scratch, "KVBENCH_EVAL_ROOT": c._configured_eval_root(),
                "KVBENCH_MIGRATION_ROOT": c.MIGRATION_ROOT,
                "HARBOR_SWEBENCH_CORPUS_SOURCE": c.CORPUS_ROOT,
                "HARBOR_KVBENCH_STATE_ROOT": c.STATE_ROOT,
                "KVBENCH_HIDDEN_NONCE_SOURCE": c.CONTAINER_NONCE_SOURCE,
                "KVBENCH_MEASUREMENT_LOCK_PATH": c.CONTAINER_LOCK_ROOT + "/" + MEASUREMENT_LOCK,
                "KVBENCH_HIDDEN_BASELINE_PATH": c.CONTAINER_HIDDEN_BASELINE,
                "KVBENCH_PUBLIC_BASELINE_PATH": c.CONTAINER_PUBLIC_BASELINE,
                "KVBENCH_VLLM_BASE_URL": c._configured_vllm_base_url(),
                "KVBENCH_BACKEND_SERVING_CONTRACT_SHA256": c.BACKEND_SERVING_CONTRACT_SHA256,
                "NVIDIA_VISIBLE_DEVICES": "void",
            }
            for key, value in env.items():
                options.extend(["--env", f"{key}={value}"])
            yield options, self.image
        finally:
            try:
                # A Direct baseline may have taken the shared lock. Never tear
                # down another operator's resources, even on a dedicated host.
                with acquire(c.HOST_LOCK_ROOT, MEASUREMENT_LOCK):
                    reconcile()
                if scratch.parent != c._configured_eval_root() or scratch.is_symlink():
                    raise CleanupError("Unsafe evaluation directory")
                # The nested trusted Docker process may have created root-owned subdirectories.
                docker("run", "--rm", "--runtime", "runc", "--env", "NVIDIA_VISIBLE_DEVICES=void",
                       "--network", "none", "--user", "root", "--log-driver", "none",
                       "--cpus", "1", "--memory", "256m", "--pids-limit", "32",
                       "--security-opt", "no-new-privileges:true",
                       "--entrypoint", "find", *bind(scratch, "/scratch", writable=True),
                       self.image, "/scratch", "-xdev", "-mindepth", "1", "-delete", timeout=120)
                scratch.rmdir()
            except Exception as exc:
                raise CleanupError("Check the dedicated KVBench host and private scratch") from exc

    def bootstrap(self, backend, handle, context, directory):
        # The released KVBench image includes both Judge executables.
        pass
