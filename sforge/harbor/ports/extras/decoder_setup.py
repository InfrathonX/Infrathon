"""Prepare LLaDA verifier inputs using the released full model validator."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(role, directory, *args):
    # Bind the prepared image, including the Harbor runtime layer, to an immutable
    # local identity. Reuse content-addressed tags for repeated runs.
    with tempfile.TemporaryDirectory(prefix="llada-image-") as tmp:
        location = Path(tmp) / "image.id"
        subprocess.run(["docker", "build", "--iidfile", location, "--target", role + "-source",
                        *args, str(directory)], timeout=3600, check=True)
        iid = location.read_text().strip()
        if not re.fullmatch("sha256:[0-9a-f]{64}", iid):
            raise ValueError("Expected an immutable local image ID")
        tag = "infrathon-local/llada-" + role + ":" + iid.split(":")[1]
        subprocess.run(["docker", "image", "tag", iid, tag], check=True, timeout=60)
        actual = subprocess.check_output(["docker", "image", "inspect", "--format", "{{.Id}}", tag],
                                         text=True, timeout=60).strip()
        if not re.fullmatch("sha256:[0-9a-f]{64}", actual):
            raise ValueError("Unable to inspect the prepared local image ID")
        return tag, actual


def prepare(port, values):
    private = Path(values["INFRATHON_ASSETS_ROOT"]) / port["slug"] / "judge"
    supplied = dict(port["provenance"])
    if (digest(private / "private_data/quality_controls.json") != supplied["QUALITY_CONTROLS_SHA256"]
            or digest(HERE / "runtime_provenance.json") != supplied["RUNTIME_PROVENANCE_SHA256"]):
        raise ValueError("LLaDA provenance or quality controls differ from the release")
    model = Path(values["HF_HUB_CACHE"]) / "models--GSAI-ML--LLaDA-8B-Instruct"
    print("Verifying LLaDA model weights and preparing local Work and Judge images.")
    validation = subprocess.check_output(
        [sys.executable, "-I", HERE / "validate_model_artifact.py", "--repo", model,
         "--manifest", HERE / "model_manifest.json", "--full"], timeout=3600)
    if json.loads(validation)["status"] != "PASS":
        raise ValueError("Full model validation failed")
    work, work_id = build("work", HERE.parent / "environment")
    judge, judge_id = build("judge", HERE, "--build-context", f"private={private}",
                            "--build-context", f"work=docker-image://{work}")
    values["INFRATHON_WORK_IMAGE"] = work
    values["INFRATHON_PREPARED_JUDGE_IMAGE"] = judge
    values["INFRATHON_LLADA_PROFILE"] = ("single" if values["INFRATHON_WORK_GPU"] ==
                                         values["INFRATHON_JUDGE_GPU"] else "dual") + "-cuda-sm80-34g"
    return dict(supplied, MODEL_VALIDATION_SHA256=hashlib.sha256(validation).hexdigest(),
                WORK_IMAGE_ID=work_id, JUDGE_IMAGE_ID=judge_id, SOURCE_DIGEST=port["image_source_digest"],
                CHECKPOINT_DIR="/logs/verifier/checkpoints")
