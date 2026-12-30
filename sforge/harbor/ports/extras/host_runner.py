#!/usr/bin/env python3
"""Run one native Harbor trial with a temporary host-side Judge launcher.

The launcher owns the Docker client. Work has no connection to it. A protected
directory mounted into the two trusted dispatchers contains only a per-run Unix
socket. No arbitrary Docker command or host path is accepted on this socket.
"""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import selectors
import signal
import socket
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import uuid

from dotenv import dotenv_values
from input_volumes import volume

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "_infrathon"))
from infrathon_runtime import archive as rules, dispatch
from infrathon_runtime.evaluate import OUTPUT_MAX_BYTES, PRIVATE_ARTIFACT_MAX_BYTES, _eval_script

PORT = json.loads((HERE / "port.json").read_text())
SPEC = json.loads((HERE / "infrathon.json").read_text())
JUDGE = SPEC["judge"]
ADAPTER = JUDGE["host_adapter"]
assert ADAPTER == PORT["launcher"] and ADAPTER in {"minference-v3", "concurrent-serving"}


def command(args, *, timeout=45, data=None, check=True):
    return subprocess.run(args, input=data, check=check, timeout=timeout, capture_output=True)


def docker(*args, **kwargs):
    return command(["docker", *args], **kwargs)


def pinned_image(reference):
    if not re.fullmatch(r"infrathon/infrathon@sha256:[a-f0-9]{64}", reference):
        raise ValueError("Expected the upstream Judge digest")
    args = ("image", "inspect", "--format", "{{.Id}}", reference)
    if docker(*args, check=False).returncode:
        docker("pull", "--quiet", reference, timeout=3600)
    image = docker(*args).stdout.decode().strip()
    if not re.fullmatch("sha256:[a-f0-9]{64}", image):
        raise RuntimeError("Cannot identify the published Judge")
    return image


def bind(source, dest, *, writable=False):
    source = Path(source)
    if source.is_symlink() or not source.is_absolute() or not source.exists():
        raise ValueError(f"Missing or unsafe mount at {source}")
    if any(c in str(source) + str(dest) for c in ",\n\r\""):
        raise ValueError("Unsupported mount path")
    option = "" if writable else ",readonly"
    return ["--mount", f"type=bind,src={source},dst={dest}{option}"]


class DockerBackend:
    """Only the methods used by the unmodified Infrathon bootstrap."""
    def authoritative_container_receipt(self, handle):
        receipt, = json.loads(docker("inspect", "--type", "container", handle.id).stdout)
        if receipt["Id"] != handle.id or receipt["State"]["Running"] is not True:
            raise RuntimeError("The Judge container changed")
        return receipt

    def exec_run(self, handle, argv, *, user):
        result = docker("exec", "-u", user, handle.id, *argv, check=False, timeout=120)
        return SimpleNamespace(exit_code=result.returncode, output=result.stdout.decode())

    def copy_to_container(self, handle, source, dest):
        docker("cp", str(source), f"{handle.id}:{dest}")


def require_request(request):
    if not re.fullmatch("[a-f0-9]{32}", request["submission_id"]):
        raise ValueError("Unexpected submission ID")
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,120}", request["run_id"]):
        raise ValueError("Unexpected run ID")
    phase = request["phase"]
    choices = {"interactive": r"agent-[1-9][0-9]*", "final": re.escape(JUDGE["final_round_id"])}
    if JUDGE.get("public_eval_cmd"):
        choices["public"] = r"public-[1-9][0-9]*"
    if phase not in choices or not re.fullmatch(choices[phase], request["round_id"]):
        raise ValueError("Submission phase and round do not match")


def read_artifact(container_id, path):
    # Never docker cp a directory or device from a completed evaluation.
    code = """import os,stat,sys
fd=os.open(sys.argv[1], os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
info=os.fstat(fd)
if not stat.S_ISREG(info.st_mode) or info.st_size>int(sys.argv[2]): sys.exit(1)
data=os.read(fd,info.st_size)
if len(data)!=info.st_size: sys.exit(1)
sys.stdout.buffer.write(data)
"""
    result = docker("exec", "-u", "root", container_id, "python3", "-I", "-c", code, path,
                    str(PRIVATE_ARTIFACT_MAX_BYTES), check=False)
    return result.stdout if result.returncode == 0 else None


def measure(container_id, eval_cmd, timeout, harbor, peer):
    """Bound both duration and output. A disappeared peer cancels the real Judge."""
    start = time.monotonic()
    out = bytearray()
    timed_out = overflow = False
    proc = subprocess.Popen(["docker", "exec", "-u", "root", container_id,
                             "/bin/bash", "-c", _eval_script(eval_cmd)], stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        with selectors.DefaultSelector() as events:
            events.register(proc.stdout, selectors.EVENT_READ)
            events.register(peer, selectors.EVENT_READ)
            finished = False
            while not finished:
                if harbor.poll() is not None:
                    raise RuntimeError("Harbor stopped")
                remaining = start + timeout - time.monotonic()
                if remaining <= 0:
                    timed_out = True
                    break
                for key, _ in events.select(min(remaining, 1)):
                    if key.fileobj is peer:
                        raise RuntimeError("Harbor dispatcher disconnected")
                    block = os.read(proc.stdout.fileno(), 65536)
                    if not block:
                        finished = True
                        break
                    if len(out) + len(block) > OUTPUT_MAX_BYTES:
                        overflow = finished = True
                        break
                    out.extend(block)
        if not (timed_out or overflow):
            proc.wait(timeout=10)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
        proc.stdout.close()
    return dict(exit_code=proc.returncode, timed_out=timed_out, overflow=overflow,
                elapsed=time.monotonic() - start, output=len(out)), out


@contextmanager
def native_judge(options, image):
    name = "infrathon-native-" + uuid.uuid4().hex
    args = ["run", "-d", "--name", name, "--network", "none", "--user", "root",
            "--pids-limit", "1024", "--log-driver", "local", "--log-opt", "max-size=8m",
            "--log-opt", "max-file=2", "--ulimit", "core=0", "--security-opt", "no-new-privileges:true",
            *options, "--entrypoint", "/bin/sleep", image, "infinity"]
    try:
        container_id = docker(*args, timeout=90).stdout.decode().strip()
        if not re.fullmatch("[a-f0-9]{64}", container_id):
            raise RuntimeError("Unexpected Docker container ID")
        yield SimpleNamespace(id=container_id)
    finally:
        # This name belongs only to this invocation. Never prune shared resources.
        try:
            removed = docker("rm", "-f", "-v", name, check=False, timeout=45)
        except (OSError, subprocess.SubprocessError) as exc:
            raise CleanupError("No Judge cleanup response. Inspect " + name) from exc
        if removed.returncode and b"No such container" not in removed.stderr:
            raise CleanupError("Judge cleanup failed. Inspect " + name)


class CleanupError(RuntimeError):
    pass


def run_one(adapter, harbor, peer, request, payload, directory):
    require_request(request)
    allowed = rules.filter_files(rules.validate_archive(payload), SPEC["submit_paths"], SPEC["submit_exclude"])
    tar = directory / "submission.tar"
    rules.write_canonical_tar(payload, allowed, str(tar))
    public = request["phase"] == "public"
    paths = [JUDGE["public_private_artifact_path"]] if public else JUDGE["private_artifact_paths"]
    eval_cmd = JUDGE["public_eval_cmd" if public else "eval_cmd"]
    timeout = JUDGE["public_eval_timeout" if public else "eval_timeout"]
    context = {key: request[key] for key in ("submission_id", "round_id", "run_id")}
    context.update(schema_version=1, private={"ARCHIVE_SHA256": request["sha256"],
                                             "EVALUATION_PHASE": request["phase"]})
    artifacts = []
    with adapter.plan(request, directory) as (options, image):
        with native_judge(options, image) as handle:
            backend = DockerBackend()
            receipt = backend.authoritative_container_receipt(handle)
            if receipt["Image"] != image:
                raise RuntimeError("Unexpected Judge image")
            adapter.bootstrap(backend, handle, context, directory)
            cwd = SPEC["cwd"]
            for key in SPEC["submit_paths"]:
                if not re.fullmatch(r"[\w.-]+", key) or key.startswith("."):
                    raise ValueError("Unsupported top-level submit path")
                docker("exec", "-u", "root", handle.id, "rm", "-rf", "--", cwd + "/" + key)
            with tar.open("rb") as stream:
                subprocess.run(["docker", "exec", "-i", "-u", "root", handle.id, "tar", "-xf", "-",
                                "-C", cwd, "--no-same-owner"], stdin=stream, check=True,
                               capture_output=True, timeout=90)
            location = "/tmp/.sforge-evaluation-context.json"
            source = directory / "context.json"
            source.write_text(json.dumps(context, allow_nan=False) + "\n")
            source.chmod(0o600)
            backend.copy_to_container(handle, source, location)
            docker("exec", handle.id, "chown", "0:0", location)
            docker("exec", handle.id, "chmod", "600", location)
            result, output = measure(handle.id, eval_cmd, timeout, harbor, peer)
            if not (result["timed_out"] or result["overflow"]):
                artifacts = [read_artifact(handle.id, path) for path in paths]
            else:
                artifacts = [None] * len(paths)
    # The Work guard must see completion only after the ephemeral Judge is gone.
    result.update(status="complete", cleaned=True, sha256=request["sha256"], submission_id=request["submission_id"],
                  artifacts=[None if data is None else len(data) for data in artifacts])
    peer.sendall(dispatch.encode(result))
    peer.sendall(output)
    for data in artifacts:
        if data:
            peer.sendall(data)


def launch(args):
    if args[:2] != ["harbor", "run"] or "--env-file" not in args:
        raise ValueError("Use the command printed by python tests/setup_run.py")
    os.umask(0o077)
    env_file = Path(args[args.index("--env-file") + 1])
    values = dict(os.environ)
    values.update(dotenv_values(env_file, interpolate=False))
    root = Path(values["INFRATHON_ASSETS_ROOT"]).resolve()
    sys.modules.setdefault("host_runner", sys.modules[__name__])
    from host_adapter import Adapter
    adapter = Adapter(values, root / PORT["slug"], PORT)
    # Never put a secret, a host path supplied by Work or a Docker socket here.
    with tempfile.TemporaryDirectory(prefix="infra-", dir="/tmp") as endpoint, \
            socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
        server.bind(endpoint + "/judge.sock")
        server.listen(1)
        server.settimeout(1.0)
        bridge = volume(endpoint, PORT["slug"])
        child = None
        try:
            child = subprocess.Popen(args, env=dict(os.environ, INFRATHON_HOST_BRIDGE=bridge),
                                     start_new_session=True)
            while child.poll() is None:
                try:
                    peer, _ = server.accept()
                except socket.timeout:
                    continue
                with peer:
                    peer.settimeout(60)
                    request = {}
                    try:
                        with tempfile.TemporaryDirectory(prefix=".judge-", dir=root) as scratch:
                            request, archive = dispatch.receive(peer.makefile("rb"))
                            run_one(adapter, child, peer, request, archive, Path(scratch))
                    except CleanupError:
                        raise
                    except Exception as exc:
                        # Subprocess arguments may contain private Docker inspect data.
                        stage = type(exc).__name__
                        if isinstance(exc, subprocess.CalledProcessError):
                            stage += f" exit={exc.returncode}"
                        print(f"Native Judge failed ({stage}).", file=sys.stderr)
                        try:
                            peer.sendall(dispatch.encode({"status": "failed", "cleaned": True,
                                                          "sha256": request.get("sha256"),
                                                          "submission_id": request.get("submission_id")}))
                        except OSError:
                            pass
            return child.returncode
        finally:
            if child is not None and child.poll() is None:
                os.killpg(child.pid, signal.SIGINT)
                try:
                    child.wait(timeout=40)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait(timeout=10)
            docker("volume", "rm", bridge, timeout=45)


def stop(*_):
    raise KeyboardInterrupt


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, stop)
    try:
        sys.exit(launch(sys.argv[1:]))
    except subprocess.SubprocessError as exc:
        sys.exit(f"Host preflight failed ({type(exc).__name__}). Check local Docker and inputs.")
    except (ValueError, OSError, RuntimeError) as exc:
        sys.exit(f"Host setup failed: {exc}")
