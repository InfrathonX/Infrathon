"""Render native Harbor task, Compose and multi-stage image definitions."""
from pathlib import Path
import json
import re

import yaml

from . import profiles

# Harbor Hub organization and version the tasks are published under.
ORGANIZATION = "infrathon"
VERSION = "1.0.0"
TEMPLATE = Path(__file__).resolve().parents[1] / "task-template"


def write(path, text, executable=False):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(text.rstrip() + "\n" if text else "", encoding="utf-8")
    path.chmod(0o755 if executable else 0o644)


def put_json(path, obj):
    write(path, json.dumps(obj, indent=2, ensure_ascii=False))


def render(name, **fields):
    """Fill the ``@field@`` marks of a file in ``task-template/``."""
    text = (TEMPLATE / name).read_text(encoding="utf-8")
    for key, value in fields.items():
        if f"@{key}@" not in text:
            raise ValueError(f"{name} has no field {key}")
        text = text.replace(f"@{key}@", str(value))
    if left := re.search(r"@[a-z_]+@", text):
        raise ValueError(f"Unfilled field {left[0]} in {name}")
    return text


def toml(port, row, description):
    hours, timeout = row["budget_hours"], row["eval_timeout"]

    def limits(role):
        v = row["limits"][role]
        return (f'build_timeout_sec = 3600.0\ncpus = {v["cpu_limit"]}\n'
                f'memory_mb = {int(v["mem_limit"].removesuffix("g")) * 1024}\ngpus = {port["gpus"][role]}')

    return render("task.toml", package=f"{ORGANIZATION}/{row['task']}", version=VERSION,
                  description=json.dumps(description, ensure_ascii=False), phase=port["phase"],
                  category=port["category"], task_id=row["task_id"], budget_hours=hours,
                  score_unit=port["score_unit"], score_direction=row["direction"],
                  agent_timeout=f"{hours * 3600}.0", verifier_timeout=f"{timeout + 900}.0",
                  drain_timeout=timeout + 2100, drain_hook_timeout=f"{timeout + 4500}.0",
                  judge_limits=limits("judge"), work_limits=limits("work"))


def device_ids(port, role):
    gpus = port["gpus"]
    start = gpus["work"] if gpus["mode"] == "separate" and role == "judge" else 0
    result = []
    for i in range(gpus[role]):
        key = "INFRATHON_" + role.upper() + "_GPU" + (f"_{i}" if i else "")
        result.append("${" + key + ":-" + str(start + i) + "}")
    return result


def compose(src, dst, port, row, manifest):
    agent, verifier = (yaml.safe_load((TEMPLATE / d / "docker-compose.yaml").read_text())
                       for d in ("environment", "tests"))
    work, judge = (agent["services"][s] for s in ("main", "judge"))
    final = verifier["services"]["main"]
    for service in (work, judge, final, agent["services"]["reviewer"]):
        service["environment"]["INFRATHON_EXPECTED_TASK"] = row["task_id"]
    wc, jc = profiles.contexts(port, src)
    wm, jm = profiles.mounts(port, manifest)
    for role, service, contexts, mounts in (
            ("work", work, wc, wm), ("judge", judge, jc, jm), ("judge", final, jc, jm)):
        spec = service["build"]
        service["environment"].update(profiles.service_environment(port, manifest, role))
        if role == "judge" and port["launcher"] == "sdv2-pipeline":
            spec["args"]["INFRATHON_HARDWARE"] = profiles.HARDWARE
        if contexts:
            spec["additional_contexts"] = contexts
        if mounts:
            service.setdefault("volumes", []).extend(mounts)
        hw = service["deploy"]["resources"]
        ids = device_ids(port, role)
        if ids:
            hw["reservations"]["devices"][0]["device_ids"] = ids
        else:
            hw.pop("reservations")
            if not hw:
                service.pop("deploy")
            service["environment"]["NVIDIA_VISIBLE_DEVICES"] = "void"
        if service is judge:
            limits = row["limits"]["judge"]
            hw["limits"].update(cpus=str(limits["cpu_limit"]), memory=limits["mem_limit"])
        if port["gpus"][role] >= 2:
            service["shm_size"] = "16g"
        if port["launcher"] == "quant-videogen" or port["launcher"].startswith("miles-"):
            # On Linux the Docker default permits an additional RAM-sized
            # swap allocation. Keep each stage within its advertised quota.
            service["memswap_limit"] = row["limits"][role]["mem_limit"]
        if port["category"] != "operator":
            service["ulimits"] = {"core": 0, "fsize": 32 * 1024**3}
        if role == "judge" and port["launcher"] in profiles.JUDGE_TMP_GIB:
            size = profiles.JUDGE_TMP_GIB[port["launcher"]]
            service["tmpfs"] = [
                re.sub(r"size=\d+g\b", f"size={size}g", mount) if mount.startswith("/tmp:") else mount
                for mount in service["tmpfs"]
            ]
        if port["launcher"].startswith("miles-"):
            slug = port["launcher"]
            key = {"miles-diffusion-wan": "mdwan", "miles-diffusion-opd": "mdopd",
                   "miles-alfworld": "alfw", "miles-opcd": "opcd", "miles-opd": "opd"}[slug]
            service["hostname"] = f"{key}-{role}"
            if role == "judge":
                # Keep both Judges offline. With implicit networking Harbor
                # shares the verifier's network namespace with its egress
                # sidecar, which Docker rejects with hostname and extra_hosts.
                service["network_mode"] = "none"
                service["extra_hosts"] = [f"{key}-{role}:127.0.0.1"]
            service["labels"] = {"org.infrathon.miles.trial": "${INFRATHON_MILES_TRIAL:-setup-required}",
                                 "org.infrathon.miles.role": role}
            if service is not final:
                service["command"] = ["python3", "-I", "/opt/infrathon/wait_for_pinning.py", *service["command"]]
            # Ray mmaps its object store as a single file under /dev/shm.
            # A smaller RLIMIT_FSIZE kills raylet before it registers.
            shm_gib = 128 if slug == "miles-diffusion-wan" else 64
            service["shm_size"] = f"{shm_gib}g"
            service["ulimits"]["fsize"] = shm_gib * 1024**3
            # The cgroup counts threads. With 32 pinned CPUs Ray's idle
            # workers and gRPC already exhaust 2048 before a job starts.
            if service is judge:
                hw["limits"]["pids"] = 8192
                # Free the dedicated memory-backed volume before Work resumes.
                service["environment"]["INFRATHON_MILES_SCRATCH"] = "1"
            else:
                service["pids_limit"] = 8192
            service["tmpfs"].append("/scratch:exec,nosuid,nodev,size=96g,mode=1777")
            service["cap_drop"] = ["NET_RAW", "SYS_PTRACE", "SYS_ADMIN"]
            if slug == "miles-diffusion-wan":
                service["ulimits"]["memlock"] = {"soft": -1, "hard": -1}
            if port["launcher"].startswith("miles-diffusion-"):
                service["tmpfs"] = [s.replace("size=8g", "size=32g") for s in service["tmpfs"]]
                agent["volumes"]["infrathon-work-tmp"]["driver_opts"]["o"] = "size=32g,mode=1777,nosuid,nodev,exec"
            elif slug == "miles-alfworld" and role == "judge":
                # The training run can exceed /tmp even when /scratch and
                # /dev/shm have headroom. Keep Work and the cgroup unchanged.
                service["tmpfs"] = [
                    re.sub(r"size=\d+g\b", "size=64g", m) if m.startswith("/tmp:") else m
                    for m in service["tmpfs"]
                ]
    for role in ("work", "judge"):
        judge["environment"]["INFRATHON_" + role.upper() + "_GPU"] = ",".join(device_ids(port, role))
    if port.get("private_session"):
        judge["command"] = ["python3", "-I", "/opt/infrathon/judge_start.py", "server"]
        for container, config in ((judge, agent), (final, verifier)):
            config.setdefault("secrets", {})["judge-session"] = {
                "file": "${INFRATHON_JUDGE_SESSION:-./empty-credential}"}
            container.setdefault("secrets", []).append({
                "source": "judge-session", "target": "/opt/infrathon/session.json", "mode": 0o400})
            if port["launcher"] == "llada-h100":
                container["build"]["args"]["INFRATHON_PREPARED_JUDGE_IMAGE"] = (
                    "${INFRATHON_PREPARED_JUDGE_IMAGE:-judge-source}")
    if port["launcher"] == "concurrent-serving":
        # Internal Work has a separate, public-address-only CONNECT route.
        # It cannot reach the private vLLM origin or the review service.
        agent["networks"]["work-internal"] = {
            "internal": True, "driver_opts": {"com.docker.network.bridge.inhibit_ipv4": "true"}}
        agent["networks"]["work-egress"] = {}
        work["networks"] = ["work-internal"]
        work["depends_on"]["work-egress"] = {"condition": "service_started"}
        work["environment"]["KVBENCH_PUBLIC_DIRECT_RATE"] = "${KVBENCH_PUBLIC_DIRECT_RATE:-}"
        for key in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"):
            work["environment"][key] = "http://work-egress:3128"
        # The gateway under test and its smoke test talk to each other on loopback.
        for key in ("NO_PROXY", "no_proxy"):
            work["environment"][key] = "127.0.0.1,localhost"
        agent["services"]["work-egress"] = {
            "build": {"context": ".", "target": "public-proxy"},
            "logging": work["logging"], "ulimits": work["ulimits"], "user": "65534:65534", "read_only": True,
            "cap_drop": ["ALL"], "security_opt": ["no-new-privileges:true"],
            "networks": ["work-internal", "work-egress"],
            "environment": {"NVIDIA_VISIBLE_DEVICES": "void"},
            "command": ["python3", "-I", "/opt/connect.py", "--allow-public-egress",
                        "--judge-forward-port", "0", "--judge-host", "127.0.0.1", "--judge-port", "1"],
            "deploy": {"resources": {"limits": {"cpus": "1", "memory": "512m", "pids": 64}}}}
    for d, data in (("environment", agent), ("tests", verifier)):
        if port["launcher"] == "concurrent-serving":
            # Only the operator's separate vLLM service needs the NVIDIA runtime.
            for service in data["services"].values():
                service["runtime"] = "runc"
        for item in port["inputs"]:
            if d == "tests" and "judge" not in item["roles"]:
                continue
            name = item["name"]
            data.setdefault("volumes", {})[name] = {
                "external": True, "name": "${" + item["variable"] + ":-infrathon-setup-required-" + name + "}"}
        if port.get("pinning_policy"):
            # Distinguish ownership from the start-event label that triggers
            # CPU binding on Work and Judge. Never own operator inputs.
            data.setdefault("networks", {}).setdefault("default", {})
            for group in ("services", "networks", "volumes"):
                for component in data.get(group, {}).values():
                    if not component.get("external"):
                        component.setdefault("labels", {})["org.infrathon.miles.owner"] = (
                            "${INFRATHON_MILES_TRIAL:-setup-required}")
        data.pop("x-bounds", None)
        text = yaml.safe_dump(data, sort_keys=False, width=1000)
        write(dst / d / "docker-compose.yaml", "# Generated by sforge-harbor export\n" + text)


def review_briefs(policy, cwd):
    """The review policy can name briefs outside the working directory. Copy those too."""
    front = re.match(r"---\n(.*?)\n---\n", policy.read_text(encoding="utf-8"), re.S)
    named = (yaml.safe_load(front[1]) or {}).get("instruction_files", ()) if front else ()
    return "".join(f"COPY --from=work {path} /opt/infrathon/review/baseline{path}\n"
                   for path in named if not Path(path).is_relative_to(cwd))


def dockerfiles(src, dst, port, row, manifest):
    launcher, cwd = port["launcher"], row["cwd"]
    # See shared.shared_files. Never address per-task config by a
    # shared path when building independently downloaded Harbor archives.
    scope = "_infrathon/tasks/" + row["task_id"]
    work = dict(first_stage="", task_files="")
    judge = dict(judge_arg="", judge_stage="judge", last_stage="",
                 review_libraries="RUN python3 -m pip install --no-cache-dir --target /opt/infrathon/review/site \\\n"
                                  "      PyYAML==6.0.2 requests==2.32.3\n")
    if port.get("pinning_policy"):
        work["task_files"] = "COPY wait_for_pinning.py /opt/infrathon/wait_for_pinning.py\n"
    if launcher == "concurrent-serving":
        work["first_stage"] = f"""FROM {port["work_image"]} AS public-proxy
USER root
COPY --chmod=0555 restricted_connect_proxy.py /opt/connect.py
USER 65534:65534
ENTRYPOINT []
"""
        work["task_files"] = """COPY --chmod=0444 RUN_BUDGET.json /app/RUN_BUDGET.json
COPY --chmod=0555 kvbench_bridge.py /opt/infrathon/kvbench
RUN ln -sfn /opt/infrathon/kvbench /usr/local/bin/kvbench
"""
        judge["review_libraries"] = (
            "RUN apt-get update && apt-get install -y --no-install-recommends python3-yaml python3-requests "
            "&& rm -rf /var/lib/apt/lists/* && mkdir -p /opt/infrathon/review/site\n")
    if launcher == "sageattention-qattn":
        work["task_files"] = ("COPY --from=public_layers --chown=0:0 . "
                              "/workspace/benchmark/fixtures/real_layers/\n")
    if launcher == "sdv2-pipeline":
        for hardware in ("h100-94gb-400w", "h100-80gb-700w"):
            path = "protected_hashes/" + hardware + ".txt"
            write(dst / "tests" / path, (src / "images/judge" / path).read_text())
    private = profiles.private_layer(port, src)
    test = (TEMPLATE / "tests/test.sh").read_text()
    if port.get("pinning_policy"):
        private += "\nCOPY wait_for_pinning.py /opt/infrathon/wait_for_pinning.py\n"
        test = test.replace("exec python3 ", "exec python3 -I /opt/infrathon/wait_for_pinning.py python3 ")
    if port.get("private_session"):
        private += "\nCOPY judge_start.py /opt/infrathon/judge_start.py\n"
        test = test.replace("python3 /opt/infrathon/runtime/infrathon_runtime/run.py final",
                            "python3 -I /opt/infrathon/judge_start.py final")
    if launcher == "llada-h100":
        judge.update(judge_arg="ARG INFRATHON_PREPARED_JUDGE_IMAGE=judge-source\n", judge_stage="judge-source",
                     last_stage="\nFROM ${INFRATHON_PREPARED_JUDGE_IMAGE} AS judge\n")
    if "--from=private " in private:
        checks = []
        filenames = []
        for asset in manifest["assets"]:
            path = asset["path"]
            if path.startswith("judge/") and not path.endswith("/"):
                name = path.removeprefix("judge/")
                if not re.fullmatch(r"[\w./-]+", name):
                    raise ValueError(f"Unexpected private filename {name!r}")
                filenames.append(name)
                checks.append(f"'{asset['sha256']}  {name}'")
        target = "target=/mnt/inputs"
        if launcher in ("sageattention-qattn", "attn-qat-train"):
            # Mounting the entire context for this one checksum transfers all
            # activation layers to BuildKit even though they are runtime volumes.
            if filenames != ["final_cases.json"]:
                raise ValueError(f"Recheck private build inputs for {launcher}")
            target = "source=final_cases.json,target=/mnt/inputs/final_cases.json"
        if checks:
            entries = " \\\n      ".join(checks)
            private = (f"RUN --mount=type=bind,from=private,{target},readonly \\\n"
                       "    cd /mnt/inputs && printf '%s\\n' \\\n      " + entries +
                       " | sha256sum -c -\n\n" + private)
    write(dst / "environment/Dockerfile", render(
        "environment/Dockerfile", work_image=port["work_image"], scope=scope, cwd=cwd, **work))
    write(dst / "tests/Dockerfile", render(
        "tests/Dockerfile", judge_image=port["judge_image"], scope=scope, cwd=cwd,
        review_briefs=review_briefs(dst / "tests/llm_judge/POLICY.md", cwd),
        judge_workdir=row["judge_workdir"] or cwd, private_layer=private, **judge))
    write(dst / "tests/test.sh", test, executable=True)
    write(dst / "environment/empty-credential", "")
    for name in (".gitignore", "environment/.dockerignore", "tests/.dockerignore"):
        write(dst / name, (TEMPLATE / name).read_text())
