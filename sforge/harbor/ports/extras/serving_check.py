"""Read-only readiness checks for the local KVBench host. Never pull or launch images."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from types import ModuleType

HERE = Path(__file__).resolve().parent


def runtime_sources(root):
    """Require the released scripts, an exact frozen runtime and no unchecked Python caches."""
    files = json.loads((HERE / "serving_files.json").read_text())
    frozen = root / "runtime/frozen"
    if frozen.resolve() != frozen or not frozen.is_dir():
        raise ValueError("Expected a clean runtime/frozen directory in INFRATHON_SERVING_ROOT")
    for source in frozen.rglob("*"):
        if source.is_symlink() or (not source.is_dir() and source.relative_to(root).as_posix() not in files):
            raise ValueError("Unexpected frozen runtime file. Export a clean copy with git archive.")
    modules = {}
    for rel, digest in files.items():
        source = root / rel
        if source.resolve() != source or not source.is_file():
            raise ValueError(f"Missing or symlinked companion file: {rel}")
        data = source.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Wrong companion revision at {rel}. See tests/port.json.")
        if rel in ("scripts/preflight.py", "scripts/stage_swebench_corpus.py"):
            modules[source.stem] = (source, data)
    # Execute only the bytes verified above, never an unchecked adjacent .pyc.
    loaded = {}
    for name, (source, data) in modules.items():
        module = ModuleType(name)
        module.__file__ = str(source)
        exec(compile(data, str(source), "exec"), module.__dict__)
        loaded[name] = module
    return loaded["preflight"], loaded["stage_swebench_corpus"]


def inspect_images(names):
    # Limit the reply to identities. Full inspect includes image environment variables.
    result = subprocess.run(["docker", "image", "inspect", "--format", "{{.Id}} {{json .RepoDigests}}",
                             *names], capture_output=True, text=True, timeout=90)
    images = []
    for line in result.stdout.splitlines():
        if not line.strip():  # Docker emits an empty line when nothing was found.
            continue
        identity, raw = line.split(" ", 1)
        if not re.fullmatch("sha256:[0-9a-f]{64}", identity):
            raise ValueError("Invalid local Docker image identity")
        images.append((identity, json.loads(raw) or []))
    if result.returncode and "no such image" not in result.stderr.lower():
        raise ValueError("Cannot inspect local images. Check the Docker daemon and context.")
    if result.returncode or len(images) != len(names):
        raise ValueError(f"Docker found {len(images)}/{len(names)} images. Check the daemon and local tags.")
    return images


def check_images(operator, stage, path):
    if not path.is_file() or path.is_symlink() or operator.sha256_file(path) != stage.EXPECTED_MANIFEST_SHA256:
        raise ValueError("Missing or incorrect SWE manifest. Run upstream scripts/stage_swebench_corpus.py.")
    entries = json.loads(path.read_bytes())["instances"]
    try:
        images = inspect_images([entry["image_name"] for entry in entries])
    except ValueError as exc:
        raise ValueError(f"SWE-bench: {exc} Run upstream scripts/stage_swebench_corpus.py.") from exc
    for entry, (image_id, refs) in zip(entries, images, strict=True):
        # Mirror stage_swebench_corpus.image_matches for classic and containerd stores.
        digest = entry["official_manifest_digest"]
        if (image_id not in {entry["image_digest"], digest}
                or not any(ref.endswith("@" + digest) for ref in refs)):
            raise ValueError(f"Wrong SWE-bench image digest for {entry['instance_id']}")
    try:
        inspect_images(operator.REQUIRED_DYNAMIC_IMAGES)
    except ValueError as exc:
        raise ValueError(f"Nested KVBench: {exc} Run upstream scripts/build_images.sh.") from exc


def check_operator(contract, operator, stage):
    """Apply the upstream checks that do not require installing the SForge agent harness."""
    check_images(operator, stage, contract.CORPUS_ROOT / "manifest.json")
    nonce = contract._configured_nonce_source()
    operator.validate_nonce_source(nonce)
    operator.validate_nonce_source(nonce, operator.EXPECTED_PUBLIC_NONCE_COMMITMENT)
    url = contract._configured_vllm_base_url()
    operator.validate_backend_endpoint(url)
    operator.validate_public_runtime_contract()
    geometry = operator.live_page_geometry(url)
    if not geometry["verified_against_live_backend"]:
        print("KVBench: vLLM did not report cache geometry. Only the declared profile is available.",
              file=sys.stderr)
    previous = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        runner = operator.load_runner()
    finally:
        sys.dont_write_bytecode = previous
    if runner.V21.tree_sha256(operator.ROOT / "oracle/reference_gateway") != operator.EXPECTED_ORACLE_TREE:
        raise ValueError("Unexpected KVBench Oracle tree")
    for suite in ("public", "hidden"):
        try:
            runner.load_and_validate_baseline(suite)
        except (OSError, KeyError, TypeError, ValueError, RuntimeError) as exc:
            raise ValueError(f"Invalid {suite} Direct baseline for this backend") from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", action="store_true", required=True,
                        help="Verify the 192 SWE-bench images and four nested services without starting a trial")
    parser.parse_args()
    if not os.environ.get("INFRATHON_SERVING_ROOT"):
        raise ValueError("Set INFRATHON_SERVING_ROOT to the pinned upstream task directory")
    operator, stage = runtime_sources(Path(os.environ["INFRATHON_SERVING_ROOT"]).expanduser().resolve())
    with tempfile.TemporaryDirectory(prefix="kvbench-manifest-") as temporary:
        manifest = stage.write_manifest(Path(temporary), *stage.load_contract(stage.DEFAULT_SOURCE))
        check_images(operator, stage, manifest)
    print("Verified 192 local SWE-bench images and four nested service tags. No workload ran.")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        sys.exit(f"KVBench image check failed: {exc}")
