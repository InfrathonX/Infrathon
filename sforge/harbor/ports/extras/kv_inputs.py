"""Materialize the ordinary KV Judge inputs outside the task, using pinned upstream code."""
import gzip
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import upstream_assets as assets

HERE = Path(__file__).resolve().parent
TASK = json.loads((HERE / "port.json").read_text())["slug"]
ZIP = TASK.startswith("kvzip-")
SOURCE = HERE / "materialize"
KVZIP_COMMIT = "5d8472975d286e3da6b52178af39d18904330c0d"
FINGERPRINT = "9c160f72a1dd42041bc19282e13e0194398b3370eb7771fb7370947cd7601b84"


def requirements(root):
    """Fail before the download when the Python that rebuilds the Judge's items lacks a package."""
    directory = root / TASK / "judge"
    needed = []
    if not (directory / "final_items.jsonl.gz").exists():
        needed += ["pyarrow", "transformers", "tokenizers", "jinja2"] if ZIP else ["pyarrow"]
    if ZIP and not (directory / "released_weights_fingerprint.pt").exists():
        needed.append("torch")
    python = os.environ.get("INFRATHON_KV_PYTHON") or sys.executable
    code = "import importlib.util as u, sys; print(*[m for m in sys.argv[1:] if u.find_spec(m) is None])"
    missing = subprocess.check_output([python, "-c", code, *needed], text=True, timeout=60).split()
    if missing:
        raise ValueError(f"The Judge's held-out items are rebuilt on this host with {python}, which lacks "
                         f"{', '.join(missing)}. Set INFRATHON_KV_PYTHON to a Python that has them. "
                         "README.md lists the commands.")


def verify_rows(path, manifest):
    """Check the identity of every scored row with the original public runtime."""
    sys.path.insert(0, str(SOURCE / "runtime"))
    try:
        rt = importlib.import_module("kv_scoring_runtime" if ZIP else "kv_eviction_runtime")
    finally:
        sys.path.pop(0)
    entries = json.loads(manifest.read_text())["items"]
    if len(entries) != (1812 if ZIP else 5000):
        raise ValueError("Incorrect final manifest size")
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for row, expected in zip(stream, entries, strict=True):
            item = json.loads(row)
            if (item["item_id"] != expected["item_id"] or
                    rt.item_sha256(item) != expected["sha256"]):
                raise ValueError("Materialized holdout does not match the pinned manifest.")


def checkout(root):
    directory = Path(os.environ.get("KV_SCORING_KVZIP_REPO", root / TASK / "build" / "KVzip"))
    if not directory.exists():
        directory.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--quiet", "--no-checkout",
                        "https://github.com/snu-mllab/KVzip.git", directory], check=True, timeout=450)
        subprocess.run(["git", "-C", directory, "checkout", "--quiet", "--detach", KVZIP_COMMIT],
                       check=True, timeout=120)
    commit = subprocess.check_output(["git", "-C", directory, "rev-parse", "HEAD"],
                                     timeout=20, text=True).strip()
    if commit != KVZIP_COMMIT:
        raise ValueError(f"Expected a KVzip checkout at {KVZIP_COMMIT}. Set KV_SCORING_KVZIP_REPO.")
    return directory


def main(root):
    os.umask(0o077)
    directory = root / TASK / "judge"
    hub = assets.hub_cache().resolve()
    items = directory / "final_items.jsonl.gz"
    manifest = directory / "final_manifest.json"
    fingerprint = directory / "released_weights_fingerprint.pt"
    for path in (items, manifest, fingerprint):
        if path.is_symlink():
            raise ValueError(f"Refusing symlink at {path}")
    env = dict(os.environ, HF_HUB_OFFLINE="1", CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1",
               OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    python = os.environ.get("INFRATHON_KV_PYTHON") or sys.executable
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        folder = Path(tmp)
        if not items.exists():
            staged = folder / items.name
            cmd = [python, SOURCE / "scripts/prepare_items.py", "materialize", "--manifest", manifest,
                   "--hf-hub", hub, "--out", staged]
            if ZIP:
                model = hub / "models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218"
                cmd += ["--model-dir", model, "--kvzip-repo", checkout(root),
                        "--private-needles", directory / "needle_private.json"]
            subprocess.run(cmd, env=env, check=True, timeout=5400)
            verify_rows(staged, manifest)
            staged.replace(items)
        else:
            verify_rows(items, manifest)
        if ZIP and not fingerprint.exists():
            staged = folder / fingerprint.name
            subprocess.run([python, SOURCE / "scripts/prepare_released_weights_fingerprint.py",
                            "--out", staged], check=True, timeout=900, env=env)
            if assets.sha256_file(staged) != FINGERPRINT:
                raise ValueError("Unexpected KVzip fingerprint. Check the pinned CPU torch version.")
            staged.replace(fingerprint)
        if ZIP and assets.sha256_file(fingerprint) != FINGERPRINT:
            raise ValueError("Unexpected KVzip fingerprint. Rebuild from the pinned checkpoints.")
    print(f"Verified all {1812 if ZIP else 5000} rows" + (" and the released-weight fingerprint." if ZIP else "."))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
