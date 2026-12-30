#!/usr/bin/python3 -I
"""Replace only the upstream public CLI's SForge HTTP transport."""
import importlib.util
import os
from pathlib import Path
import runpy
import sys
import uuid

loader = importlib.util.spec_from_file_location("public_kvbench", "/opt/kvbench-public/kvbench.py")
kv = importlib.util.module_from_spec(loader)
sys.modules[loader.name] = kv
loader.loader.exec_module(kv)
client = runpy.run_path("/usr/local/bin/sforge-submit")
cfg = client["load_config"]()
outbox = Path(cfg["outbox"])


def config(cls):
    return cls("", "", Path(os.getenv("KVBENCH_SUBMISSION_ROOT", "/app/submission")),
               Path(os.getenv("KVBENCH_PUBLIC_EVALS_DIR", "/app/public_evals")),
               kv._positive_float_from_env("KVBENCH_PUBLIC_POLL_INTERVAL_SEC", kv.DEFAULT_POLL_INTERVAL_SEC),
               kv._positive_float_from_env("KVBENCH_PUBLIC_TIMEOUT_SEC", cfg["max_wait_seconds"]))


def submit(_config, archive_path):
    sid = uuid.uuid4().hex
    inbox = Path(cfg["inbox"])
    partial, dest = inbox / f".{sid}.partial", inbox / f"req-{sid}.public.tar.gz"
    try:
        with archive_path.open("rb") as source, partial.open("xb") as target:
            data = source.read(kv.MAX_ARCHIVE_BYTES + 1)
            if len(data) > kv.MAX_ARCHIVE_BYTES:
                raise kv.KvbenchError("Public snapshot too large")
            target.write(data)
        partial.chmod(0o644)
        client["guard_request"](client["REGISTER"], sid, b"registered")
        os.replace(partial, dest)
        accepted = client["wait_for"](outbox / "results" / (sid + ".json"), lambda data: True, 120, 0.5)
        if not accepted or accepted.get("status") == "rejected":
            raise kv.KvbenchError((accepted or {}).get("detail", "No response from public Judge"))
        return accepted
    finally:
        partial.unlink(missing_ok=True)
        dest.unlink(missing_ok=True)


def get(_config, method, path, **_kwargs):
    if method == "GET" and path.startswith("/api/v1/public/history?"):
        ready = client["read_json"](outbox / "ready")
        if ready:
            return {"ready": True, "task_id": ready.get("task_id")}
    if method == "GET" and path.startswith("/api/v1/result/"):
        sid = path.removeprefix("/api/v1/result/")
        if len(sid) == 32 and all(c in "0123456789abcdef" for c in sid):
            result = client["read_json"](outbox / "results" / (sid + ".json"))
            if result:
                return result
    raise kv.KvbenchError("Public Judge unavailable")


kv.ClientConfig.from_environment = classmethod(config)
kv.submit_public_archive = submit
kv.request_json = get
if __name__ == "__main__":
    sys.exit(kv.main())
