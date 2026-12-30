"""Provision read-only Docker volumes for verified inputs and pinned model snapshots."""
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

MARKER = "org.infrathon.input.v1"


def docker(*args):
    return subprocess.check_output(["docker", *args], timeout=30, text=True).strip()


def volume(path, scope):
    path = Path(path).resolve(strict=True)
    if not path.is_dir() or path == Path("/") or any(c in str(path) for c in ",\n\r"):
        raise ValueError("Expected one existing input directory on the local Docker host")
    token = hashlib.sha256(f"{scope}\0{path}".encode()).hexdigest()[:24]
    name = "infrathon-input-" + token
    wanted = {"type": "none", "o": "bind,ro", "device": str(path)}
    # Docker's create is idempotent. Inspect the actual definition on reuse.
    args = [flag for k, v in wanted.items() for flag in ("--opt", f"{k}={v}")]
    if docker("volume", "create", "--driver", "local", "--label", f"{MARKER}={token}", *args, name) != name:
        raise ValueError("Unexpected Docker volume name")
    found, = json.loads(docker("volume", "inspect", name))
    if (found["Driver"] != "local" or found["Options"] != wanted
            or (found.get("Labels") or {}).get(MARKER) != token):
        raise ValueError("Conflicting input volume. No existing volume was changed.")
    return name


def _model_hub(port, root, cache):
    """Expose only pinned snapshots. HF shared blobs can live outside the mounted repo."""
    names = {entry["path"] for entry in port["inputs"] if entry["root"] == "hf"}
    if not names:
        return cache
    import upstream_assets as assets

    models = {}
    for item in assets.load_manifest(port["slug"])["assets"]:
        source = item["source"]
        if not assets._cached(item) or source["repo_type"] != "model":
            continue
        name = "models--" + source["repo_id"].replace("/", "--")
        if name in names:
            if name in models:
                raise ValueError(f"Multiple revisions for {name}")
            models[name] = item
    if models.keys() != names:
        raise ValueError("Missing pinned manifest for a model volume")

    pins = sorted((k, v["source"]["revision"], v["sha256"]) for k, v in models.items())
    key = hashlib.sha256(json.dumps(pins).encode()).hexdigest()
    parent = root.resolve() / ".infrathon-models"
    hub = parent / key
    if hub.resolve() != hub:
        raise ValueError("Refusing a symlink in the model staging path")
    if not hub.exists():
        parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent) as tmp:
            staged = Path(tmp) / "hub"
            for name, revision, checksum in pins:
                repo = staged / name
                snapshot = Path("snapshots") / revision
                source = cache / name / snapshot
                if not source.resolve().is_relative_to(cache.resolve()):
                    raise ValueError("Model snapshot escapes its cache root")
                # Hard-link readable files on the same filesystem. Copy only
                # when necessary. No chmod or refs/main changes in the HF cache.
                assets._install_tree(source, repo / snapshot, checksum, judge_only=False,
                                     from_cache=True, stamp=staged / (name + ".json"))
                (repo / "refs").mkdir()
                (repo / "refs/main").write_text(revision)
                for folder in (repo, repo / "snapshots", repo / "refs"):
                    folder.chmod(0o755)
                (repo / "refs/main").chmod(0o644)
            try:
                staged.rename(hub)
            except OSError:
                if not hub.is_dir() or hub.is_symlink():
                    raise
                # Another concurrent setup installed this group. Validate it too.
    for name, revision, _ in pins:
        repo = hub / name
        target = repo / "snapshots" / revision
        ref = repo / "refs/main"
        flat = dict(models[name], source={"kind": "hf", "layout": "flat"})
        if (target.resolve() != target or ref.resolve() != ref or ref.read_text() != revision
                or not assets._current(target, flat, hub / (name + ".json"))
                or assets._unreadable_public_blob(target, flat)):
            raise ValueError(f"Invalid staged model at {hub}. Check the input cache before re-staging.")
    return hub


def provision(port, values):
    hub = _model_hub(port, Path(values["INFRATHON_ASSETS_ROOT"]), Path(values["HF_HUB_CACHE"]))
    values["HF_HUB_CACHE"] = str(hub)
    roots = {"asset": Path(values["INFRATHON_ASSETS_ROOT"]) / port["slug"],
             "hf": hub}
    for entry in port["inputs"]:
        if entry["root"] == "bridge":
            continue  # Ephemeral. The native Judge launcher owns this volume.
        rel = entry["path"].replace("{hardware}", values["INFRATHON_HARDWARE"])
        root = roots[entry["root"]].resolve()
        source = root / rel
        if not source.resolve().is_relative_to(root) or source.is_symlink():
            raise ValueError("Input directory escapes its cache root")
        if entry["target"] == "/judge_private":
            info = source.stat()
            # uid 1001 runs the untrusted code in the released Miles images.
            if info.st_uid == 1001 or info.st_mode & 0o077:
                raise ValueError("The Miles private directory must be inaccessible to uid 1001 and mode 0700")
        values[entry["variable"]] = volume(source, port["slug"])
