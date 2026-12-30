"""Load one private cohort into the trusted server and independent final verifier."""
import json
import os
from pathlib import Path
import re
import stat
import sys

ROOT = Path("/opt/infrathon")
TARGET = ROOT / "runtime/infrathon_runtime/run.py"


def configure(root):
    private = root / "session.json"
    if os.getuid() != 0 or root.stat().st_uid != 0 or root.stat().st_mode & 0o077:
        raise ValueError("The session parent must be private to root")
    info = private.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_size > 8192 or info.st_mode & 0o077:
        raise ValueError("Expected a private configuration. Use python tests/setup_run.py")
    data = json.loads(private.read_text())
    task = json.loads((root / "task.json").read_text())["task_id"]
    if data.get("task") != task or not re.fullmatch("[0-9a-f]{64}", data["secret"]):
        raise ValueError("Invalid Judge session")
    if task == "eagle3_spec_decode_engine_qwen3_8b_h100_v1":
        os.environ["EAGLE3_COHORT_SECRET"] = data["secret"]
    elif task == "llada_h100_decoder_optimization_v2":
        context = data["context"]
        if context["CHECKPOINT_DIR"] != "/logs/verifier/checkpoints":
            raise ValueError("Unexpected LLaDA checkpoint directory")
        path = Path(context["CHECKPOINT_DIR"])
        path.mkdir(mode=0o700, parents=True, exist_ok=True)
        if path.is_symlink() or path.stat().st_uid != 0 or path.stat().st_mode & 0o077:
            raise ValueError("LLaDA checkpoints must be root-private")
        for name, value in dict(context, COHORT_SECRET=data["secret"]).items():
            if not re.fullmatch("[A-Z_0-9]+", name) or not isinstance(value, str):
                raise ValueError("Invalid LLaDA context")
            os.environ["INFRATHON_PRIVATE_CONTEXT_" + name] = value
    else:
        raise ValueError("Unexpected cohort task")


if __name__ == "__main__":
    if sys.argv[1:] not in (["server"], ["final"]):
        sys.exit("Expected one Judge phase")
    configure(ROOT)
    os.execv(sys.executable, [sys.executable, "-I", str(TARGET), sys.argv[1]])
