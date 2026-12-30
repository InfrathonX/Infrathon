"""Verify the released LLaDA calibration and reproduce its provenance format."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def sha(data):
    return hashlib.sha256(data).hexdigest()


def provenance(src):
    root = src.parents[2]
    files = sorted(str(p.relative_to(root)) for p in (root / "sforge").rglob("*.py") if p.is_file())
    if not files:
        raise ValueError("Export the sforge source directory at the pinned revision")
    # Equivalent to LC_ALL=C sort -z followed by sha256sum in eval_archive.sh.
    checksums = "".join(f"{sha((root / f).read_bytes())}  {f}\n" for f in files)
    verifier = src / "images/judge/verifier"
    return {"schema_version": 1,
            "sforge_runtime": {"scope": "all_sforge_python", "files": files, "file_count": len(files),
                               "sha256": sha(checksums.encode()),
                               "file_set_sha256": sha(("\n".join(files) + "\n").encode())},
            "judge_invariant_core": {name + "_sha256": sha((verifier / (name + ".py")).read_bytes())
                                     for name in ("verify_decoder", "candidate_worker", "cohort",
                                                  "quality", "source_admission")}}


def verify_controls(src):
    # Verify the two quality controls and the producer archive without
    # writing into the operator's checkout or packaging generated archives.
    with tempfile.TemporaryDirectory(prefix="controls-") as tmp:
        tree = Path(tmp)
        for rel in ("images/work/workdir/decoder_lab/solutions/decoder_v001/candidate.py",
                    "host_reference/corrected_decoder/candidate.py", "quality_controls.json"):
            (tree / rel).parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(src / rel, tree / rel)
        subprocess.run([sys.executable, "-B", src / "scripts/make_reference_archives.py",
                        "--task-root", tree, "--stress-extra-mib", "61440"],
                       stdout=subprocess.DEVNULL, timeout=30, check=True)
        verified = subprocess.check_output(
            [sys.executable, "-B", src / "scripts/validate_quality_controls.py", "--task-root", tree,
             "--require-precommitted", "--verify-archive-hashes"], timeout=30, text=True).strip()
        if verified != sha((src / "quality_controls.json").read_bytes()):
            raise ValueError("LLaDA quality-control commitment differs")
        return verified


def install(src, tests):
    data = provenance(src)
    snapshot = (json.dumps(data, sort_keys=True, indent=2) + "\n").encode()
    (tests / "runtime_provenance.json").write_bytes(snapshot)
    for rel in ("scripts/validate_model_artifact.py", "docs/model_manifest.json"):
        shutil.copyfile(src / rel, tests / Path(rel).name)
    runtime = data["sforge_runtime"]
    return {"RUNTIME_PROVENANCE_SHA256": sha(snapshot),
            "SFORGE_RUNTIME_FILE_COUNT": str(runtime["file_count"]),
            "SFORGE_RUNTIME_FILE_SET_SHA256": runtime["file_set_sha256"],
            "SFORGE_RUNTIME_SHA256": runtime["sha256"],
            "RUNTIME_ENTRY_SHA256": sha((src / "scripts/sforge_h100_entry.py").read_bytes()),
            "QUALITY_CONTROLS_SHA256": verify_controls(src),
            **{"JUDGE_" + key.upper(): value for key, value in data["judge_invariant_core"].items()}}
