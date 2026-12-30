"""Run one native Harbor job with the upstream Miles CPU and NUMA binding.

Only containers carrying this invocation's random label are considered. Work
and both Judges wait for a verified binding. The Docker client stays on host.
"""
import json
import os
from pathlib import Path
import re
import selectors
import signal
import subprocess
import sys
import time
import uuid

from dotenv import dotenv_values

HERE = Path(__file__).resolve().parent
HOST = HERE / "host"
sys.path.insert(0, str(HOST))
from miles_common import cpu_pinning, gpu_profile
from sforge.harness.host_topology import parse_cpulist

OWNER = "org.infrathon.miles.owner"
LABEL = "org.infrathon.miles.trial"
ROLE = "org.infrathon.miles.role"


def resources(port, values):
    profile = "dual-cuda-sm90-nccl" + ("-80g" if values["INFRATHON_HARDWARE"] == "h100-80gb-700w" else "")
    expected = port["pinning_policy"][profile]
    diffusion = port["launcher"].startswith("miles-diffusion-")
    policy = {"SFORGE_CPUSET": "auto"}
    if expected.endswith(":undersize=allow"):
        # Preserve the qualification's policy even on hosts whose pair has
        # more cores than the reference host.
        policy["SFORGE_CPUSET_UNDERSIZE"] = "allow"
    plans = {}
    for role in ("work", "judge"):
        key = "INFRATHON_" + role.upper() + "_GPU"
        indices = [int(values[key]), int(values[key + "_1"])]
        if role == "judge" and list(map(str, indices)) == plans["work"]["ids"]:
            plans[role] = dict(plans["work"])
            continue
        pair = gpu_profile.admit(HERE / "device_profiles.json", indices, profile_id=profile)
        resolved = cpu_pinning.resolve(pair["gpu_uuids"], None if diffusion else 24,
                                       environ=policy, harness_root=HOST)
        plan = resolved["record"]["roles"][role]
        if plan["policy_id"] != expected or not (plan["cpuset_cpus"] and plan["cpuset_mems"]):
            raise ValueError(f"{role} CPU policy does not match the published hardware qualification")
        quota = 24
        if diffusion:
            quota = max(plan["cpu_count"], 24 if port["launcher"] == "miles-diffusion-opd" else 1)
        plans[role] = dict(ids=list(map(str, indices)), cpus=plan["cpuset_cpus"],
                           mems=plan["cpuset_mems"], quota=quota, uuids=pair["gpu_uuids"])
    w, j = plans.values()
    if w["ids"] != j["ids"] and (
            set(w["ids"]) & set(j["ids"]) or set(parse_cpulist(w["cpus"])) & set(parse_cpulist(j["cpus"]))):
        raise ValueError("Separate Miles pairs need disjoint devices and CPU slices")
    return plans


def docker(*args):
    return subprocess.check_output(["docker", *args], text=True, timeout=25).strip()


def inspect(cid):
    # Never read other containers' full env arrays or credentials.
    fmt = '[{{json .Id}},{{json .Config.Labels}},{{json .HostConfig}}]'
    return json.loads(docker("container", "inspect", "--format", fmt, cid))


def bind_container(cid, trial, plans):
    if not re.fullmatch("[a-f0-9]{64}", cid):
        raise ValueError("Unexpected container id")
    actual, labels, config = inspect(cid)
    if actual != cid or labels.get(LABEL) != trial or labels.get(ROLE) not in plans:
        raise ValueError("Unexpected container labels")
    role = labels[ROLE]
    plan = plans[role]
    requests = config.get("DeviceRequests") or []
    if (len(requests) != 1 or requests[0]["Driver"] != "nvidia"
            or requests[0]["DeviceIDs"] != plan["ids"] or config.get("Privileged")):
        raise ValueError("Unexpected Miles GPU allocation")
    docker("update", "--cpuset-cpus", plan["cpus"], "--cpuset-mems", plan["mems"],
           "--cpus", str(plan["quota"]), cid)
    _, _, actual = inspect(cid)
    if (actual["CpusetCpus"] != plan["cpus"] or actual["CpusetMems"] != plan["mems"]
            or actual["NanoCpus"] != int(plan["quota"]) * 10**9):
        raise RuntimeError("Docker CPU or NUMA binding differs")
    proof = """import os,sys
from pathlib import Path
status=dict(row.split(':',1) for row in Path('/proc/self/status').read_text().splitlines() if ':' in row)
if (status['Cpus_allowed_list'].strip(),status['Mems_allowed_list'].strip()) != tuple(sys.argv[1:]):
    sys.exit('Effective CPU or memory mask differs')
fd=os.open('/run/infrathon-miles-ready',os.O_CREAT|os.O_EXCL|os.O_WRONLY|os.O_NOFOLLOW,0o400)
os.close(fd)
"""
    docker("exec", "-u", "0", cid, "python3", "-I", "-c", proof, plan["cpus"], plan["mems"])
    print(f"Miles {role} {cid[:12]} CPUs {plan['cpus']} NUMA {plan['mems']} quota {plan['quota']}", flush=True)


def cleanup_interrupted(trial, timeout=45):
    """Reclaim just this invocation if Harbor could not finish compose down."""
    if not re.fullmatch(r"[a-f0-9]{32}", trial):
        raise ValueError("Unsafe Miles cleanup selector")
    deadline = time.monotonic() + timeout
    match = f"{OWNER}={trial}"

    def call(*args):
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError
        return subprocess.check_output(["docker", *args], text=True, stderr=subprocess.DEVNULL,
                                       timeout=min(10, left)).splitlines()

    def remove_egress(network):
        # Harbor injects this service after loading the task's own YAML.
        # It has no owner label. Restrict the lookup to the unique owned
        # network ID, the exact Compose project, and the built-in service.
        fmt = ('{{index .Labels "' + OWNER + '"}} {{index .Labels "com.docker.compose.project"}} '
               '{{index .Labels "com.docker.compose.network"}}')
        [owner] = call("network", "inspect", "--format", fmt, network)
        found = re.fullmatch(re.escape(trial) + r" ([a-z0-9][a-z0-9_-]+__verifier__trial) default", owner)
        if not found:
            return
        ids = call("container", "ls", "--all", "--no-trunc", "--quiet", "--filter", "network=" + network,
                   "--filter", "label=com.docker.compose.project=" + found[1],
                   "--filter", "label=com.docker.compose.service=harbor-docker-egress-control-sidecar")
        if ids:
            if len(ids) != 1 or not re.fullmatch("[a-f0-9]{64}", ids[0]):
                raise RuntimeError("Unexpected Harbor egress identity")
            call("container", "rm", "--force", ids[0])

    # A container can be stopping while Docker's client times out. Always
    # confirm removal with a fresh label query before declaring success.
    quiet = 0
    while time.monotonic() < deadline:
        try:
            for kind in ("container", "network", "volume"):
                flags = [] if kind == "volume" else ["--no-trunc"]
                if kind == "container":
                    flags.append("--all")
                ids = call(kind, "ls", "--filter", "label=" + match, "--quiet", *flags)
                if not ids:
                    continue
                quiet = 0
                for item in ids:
                    pattern = r"[a-f0-9]{64}" if kind != "volume" else r"[a-zA-Z0-9][a-zA-Z0-9_.-]+"
                    if not re.fullmatch(pattern, item):
                        raise RuntimeError("Unexpected Docker resource identifier")
                if kind == "volume":
                    # Volume names, unlike IDs, are reusable. Only ephemeral
                    # volumes have the owner label. Recheck before deletion.
                    for name in ids:
                        fmt = '{{index .Labels "' + OWNER + '"}}'
                        if call("volume", "inspect", "--format", fmt, name) == [trial]:
                            call("volume", "rm", name)
                elif kind == "container":
                    call(kind, "rm", "--force", *ids)
                else:
                    for network in ids:
                        remove_egress(network)
                    call(kind, "rm", *ids)
                break  # Verify this kind is gone before the next one.
            else:
                quiet += 1
                if quiet == 2:
                    return
        except (OSError, subprocess.SubprocessError):
            quiet = 0
        time.sleep(0.5)
    raise RuntimeError(f"Miles cleanup incomplete. Inspect Docker resources with label {match}")


def finish(events, child, trial, interrupted):
    # Preserve the native drain window and any collected result. A second
    # interrupt must not abort the bounded fallback after a cancelled run.
    handlers = {}
    if interrupted:
        for sig in (signal.SIGINT, signal.SIGTERM):
            handlers[sig] = signal.signal(sig, signal.SIG_IGN)
    try:
        try:
            if events.poll() is None:
                events.terminate()
                try:
                    events.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    events.kill()
            if child is not None and child.poll() is None:
                try:
                    os.killpg(child.pid, signal.SIGINT)
                    child.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait(timeout=10)
                except ProcessLookupError:
                    child.wait(timeout=10)
        finally:
            if interrupted:
                cleanup_interrupted(trial)
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)



def run(args, plans):
    trial = uuid.uuid4().hex
    start = ["docker", "events", "--since", "3s", "--filter", "type=container", "--filter", "event=start",
             "--filter", f"label={LABEL}={trial}", "--format", "{{.Actor.ID}}"]
    with subprocess.Popen(start, stdout=subprocess.PIPE, start_new_session=True) as events:
        child = None
        try:
            child = subprocess.Popen(args, env=dict(os.environ, INFRATHON_MILES_TRIAL=trial),
                                     start_new_session=True)
            with selectors.DefaultSelector() as stream:
                stream.register(events.stdout, selectors.EVENT_READ)
                pending = b""
                while child.poll() is None:
                    if not stream.select(timeout=1):
                        continue
                    data = os.read(events.stdout.fileno(), 4096)
                    if not data or len(pending) > 128:
                        raise RuntimeError("Lost Docker event stream")
                    pending += data
                    while b"\n" in pending:
                        line, pending = pending.split(b"\n", 1)
                        bind_container(line.decode(), trial, plans)
            return child.returncode
        finally:
            interrupted = child is not None and (sys.exc_info()[0] is not None
                                                  or child.poll() is None or child.returncode < 0)
            finish(events, child, trial, interrupted)


def stop(*_):
    raise KeyboardInterrupt


def main(args):
    if args[:2] != ["harbor", "run"] or "--env-file" not in args:
        raise ValueError("Use the command from python tests/setup_run.py")
    values = dotenv_values(Path(args[args.index("--env-file") + 1]), interpolate=False)
    port = json.loads((HERE / "port.json").read_text())
    return run(args, resources(port, values))


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, stop)
    try:
        sys.exit(main(sys.argv[1:]))
    except (ValueError, KeyError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
        sys.exit(f"Miles launch failed: {exc}")
