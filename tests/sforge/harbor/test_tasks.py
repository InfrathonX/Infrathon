"""Static checks every exported task has to pass."""

import hashlib
import json
import shutil
import tomllib
from pathlib import Path

import pytest

from infrathon_runtime import spec as spec_module

from sforge.harbor import export as exporter
from sforge.harbor import shared
from sforge.harbor.inventory import inventory

from _harbor_support import REVIEW, SOURCE, TASKS as EXPORT

TASKS = sorted(p for p in EXPORT.iterdir() if (p / "task.toml").is_file())


def test_all_tasks_are_exported_and_a_second_export_changes_nothing():
    assert len(TASKS) == 25
    assert exporter.export(EXPORT, source=SOURCE, check=True) == (25, [])


@pytest.mark.parametrize("task", TASKS, ids=lambda p: p.name)
def test_task_layout(task):
    config = tomllib.loads((task / "task.toml").read_text())
    spec = spec_module.parse_spec(json.loads((task / "tests" / "infrathon.json").read_text()))
    assert config["verifier"]["environment_mode"] == "separate"
    assert {"source": "/var/lib/infrathon/export", "service": "judge"} in config["artifacts"]
    hooks = config["verifier"]["collect"]
    assert [h.get("service", "main") for h in hooks] == ["main", "judge"]
    # The verifier must outlast one evaluation, the drain hook a running one.
    assert config["verifier"]["timeout_sec"] > spec.judge.eval_timeout
    assert hooks[1]["timeout_sec"] > spec.judge.eval_timeout
    for name in ("instruction.md", "environment/Dockerfile", "environment/docker-compose.yaml",
                 "tests/Dockerfile", "tests/test.sh", "solution/solve.sh",
                 "environment/_infrathon/sforge-submit"):
        assert (task / name).is_file(), name
    # Hidden inputs are named build contexts outside the repository.
    assert not list(task.rglob("final_cases.json"))
    if json.loads((task / "tests/port.json").read_text())["inputs"]:
        assert (task / "tests/input_volumes.py").is_file()
        assert "INFRATHON_ASSETS_ROOT" in (task / "tests/port_setup.py").read_text()
    else:
        assert "INFRATHON_ASSETS_ROOT" in (task / "environment" / "docker-compose.yaml").read_text()
    assert "network_mode: none" in (task / "environment" / "docker-compose.yaml").read_text()


def _compose(task):
    import yaml
    return yaml.safe_load((task / "environment" / "docker-compose.yaml").read_text())


@pytest.mark.parametrize("task", TASKS, ids=lambda p: p.name)
def test_work_guard_and_limits(task):
    import yaml

    config = tomllib.loads((task / "task.toml").read_text())
    compose = _compose(task)
    services = compose["services"]
    required = {"main", "judge", "reviewer", "review-egress"}
    if task.name.startswith("concurrent-agent-serving-"):
        required.add("work-egress")
    assert set(services) == required
    work = services["main"]
    assert config["agent"]["user"] == "agent"
    assert config["verifier"]["collect"][0]["user"] == "root"
    assert "submit.sock" in config["environment"]["healthcheck"]["command"]
    assert work["user"] == "0:0" and work["init"] is False
    guard = ["python3", "-I", "/opt/infrathon/work_guard.py"]
    if task.name.startswith("miles-"):
        guard = ["python3", "-I", "/opt/infrathon/wait_for_pinning.py", *guard]
        assert (task / "tests/miles_runner.py").is_file()
    assert work["command"] == guard
    dockerfile = (task / "environment/Dockerfile").read_text()
    assert "_infrathon/work_guard.py" in dockerfile
    assert "_infrathon/pidfd.c" in dockerfile and "/opt/infrathon/pidfd.so" in dockerfile
    assert not any("docker.sock" in str(v) for v in work["volumes"])
    assert "required" in services["judge"]["environment"]["INFRATHON_WORK_PAUSE"]
    inbox = compose["volumes"]["infrathon-inbox"]["driver_opts"]
    assert inbox["type"] == "tmpfs" and "size=" in inbox["o"]
    # An inline /tmp can hide files from Docker Compose cp, which Harbor
    # uses for agent instructions and setup. Use a bounded named tmpfs.
    temp = [v for v in work["volumes"] if isinstance(v, dict) and v.get("target") == "/tmp"]
    assert len(temp) == 1 and temp[0]["type"] == "volume" and temp[0]["volume"]["nocopy"]
    opts = compose["volumes"][temp[0]["source"]]["driver_opts"]
    assert opts["type"] == opts["device"] == "tmpfs"
    assert {"mode=1777", "nodev", "nosuid", "exec"} <= set(opts["o"].split(","))
    assert "size=" in opts["o"] and not any(m.startswith("/tmp:") for m in work["tmpfs"])
    final = yaml.safe_load((task / "tests/docker-compose.yaml").read_text())["services"]["main"]
    for service in (*services.values(), final):
        assert not service.get("privileged") and "pid" not in service
        assert service.get("pids_limit") or service["deploy"]["resources"]["limits"]["pids"]
        assert service["ulimits"]["core"] == 0 and service["ulimits"]["fsize"] > 0
        assert {"max-size", "max-file"} <= service["logging"]["options"].keys()
        if not service.get("read_only"):
            paths = ("/var/tmp:",) if service is work else ("/tmp:", "/var/tmp:")
            for path in paths:
                assert any(m.startswith(path) and "size=" in m for m in service["tmpfs"])


@pytest.mark.parametrize("task", TASKS, ids=lambda p: p.name)
def test_integrity_review_is_wired(task):
    """The LLM integrity review is part of every task (README "LLM integrity review")."""
    config = tomllib.loads((task / "task.toml").read_text())
    spec_data = json.loads((task / "tests" / "infrathon.json").read_text())
    spec = spec_module.parse_spec(spec_data)
    services = _compose(task)["services"]

    # What the reviewer is told about the task matches what the Judge enforces.
    review_task = json.loads((task / "tests" / "llm_judge" / "task.json").read_text())
    for key in ("task_id", "cwd", "submit_paths", "submit_exclude"):
        assert review_task[key] == spec_data[key], key
    assert review_task["agent_query"].strip()
    assert (task / "tests" / "llm_judge" / "POLICY.md").is_file()
    # The agent is told that submissions are reviewed.
    assert "### Scope Review" in (task / "instruction.md").read_text()

    def volume_names(service):
        return {volume["source"] if isinstance(volume, dict) else volume.split(":")[0]
                for volume in services[service].get("volumes", [])}

    # Judge <-> reviewer exchange, one direction per volume.
    judge, reviewer = services["judge"]["volumes"], services["reviewer"]["volumes"]
    assert "infrathon-review-in:/infrathon/review-in" in judge
    assert "infrathon-review-out:/infrathon/review-out:ro" in judge
    assert "infrathon-review-in:/infrathon/review-in:ro" in reviewer
    assert "infrathon-review-out:/infrathon/review-out" in reviewer
    assert services["judge"]["depends_on"]["reviewer"]["condition"] == "service_healthy"
    assert services["judge"]["environment"]["INFRATHON_REVIEW_MODE"] == \
        "${SFORGE_LLM_JUDGE_MODE:-enforce}"
    # The reviewer and its proxy share nothing with the Work container ...
    shared = volume_names("main")
    for name in ("reviewer", "review-egress"):
        assert not (volume_names(name) & shared), name
        assert "/var/run/docker.sock" not in " ".join(map(str, services[name].get("volumes", [])))
    # ... have no GPU, and the reviewer has no network but the internal one.
    for name in ("reviewer", "review-egress"):
        assert services[name]["environment"]["NVIDIA_VISIBLE_DEVICES"] == "void", name
        assert "devices" not in json.dumps(services[name].get("deploy", {})), name
    assert services["reviewer"]["networks"] == ["infrathon-review"]
    for setting in ("SFORGE_LLM_JUDGE_NETWORK", "SFORGE_LLM_JUDGE_WEB_SEARCH"):
        assert services["reviewer"]["environment"][setting] == f"${{{setting}:-}}"
        assert all(setting not in services[name].get("environment", {})
                   for name in ("main", "judge", "review-egress"))
    networks = _compose(task)["networks"]
    assert networks["infrathon-review"]["internal"] is True
    assert set(services["review-egress"]["networks"]) == {"infrathon-review",
                                                          "infrathon-review-egress"}
    assert services["review-egress"]["user"] == "65534:65534"
    assert services["judge"]["network_mode"] == "none"
    if task.name.startswith("concurrent-agent-serving-"):
        assert services["main"]["networks"] == ["work-internal"]
        assert _compose(task)["networks"]["work-internal"]["internal"]
        assert services["work-egress"]["networks"] == ["work-internal", "work-egress"]
        assert not services["work-egress"].get("volumes")
        assert not services["work-egress"].get("secrets")
    else:
        assert "networks" not in services["main"]

    # The reviewer image is built without the hidden data: its stage comes
    # before the stage that copies the private context and is not based on it.
    dockerfile = (task / "tests" / "Dockerfile").read_text()
    stages = [line.split()[-1] for line in dockerfile.splitlines()
              if line.startswith("FROM ") and " AS " in line]
    assert stages[-1] == "judge", stages          # Harbor's verifier builds the last stage
    assert "FROM judge-public AS reviewer-source" in dockerfile
    reviewer_stage = dockerfile.split("FROM judge-public AS reviewer-source")[1].split("\nFROM ")[0]
    assert "_infrathon/review/web_proxy.py" in reviewer_stage
    assert "--from=private" not in reviewer_stage
    public_stage = dockerfile.split("\nFROM ")[0]
    assert "--from=private" not in public_stage
    assert services["reviewer"]["build"]["target"] == "reviewer"
    assert services["reviewer"]["build"]["additional_contexts"] == {"work": "service:main"}
    assert "private" not in json.dumps(services["reviewer"]["build"])

    # Audit trail is exported; time limits cover a review in front of an evaluation.
    assert {"source": "/var/lib/infrathon/review", "service": "reviewer"} in config["artifacts"]
    review_seconds = 1800 + 180
    drain = config["verifier"]["collect"][1]
    drain_timeout = float(drain["command"].split("--timeout")[1].split()[0])
    assert drain_timeout >= review_seconds + spec.judge.eval_timeout
    assert drain["timeout_sec"] >= drain_timeout + review_seconds
    client = json.loads((task / "environment" / "_infrathon" / "client.json").read_text())
    assert client["max_wait_seconds"] >= review_seconds + spec.judge.eval_timeout
    for path in ("tests/_infrathon/review/sforge/harness/llm_judge/reviewer.py",
                 "tests/_infrathon/review/egress_launcher.py",
                 "tests/_infrathon/review/web_proxy.py",
                 "tests/_infrathon/review/build_agent_runtime.sh",
                 "tests/_infrathon/infrathon_runtime/review_web.py",
                 "tests/_infrathon/infrathon_runtime/reviewer.py"):
        assert (task / path).is_file(), path


@pytest.mark.parametrize("row", inventory(SOURCE), ids=lambda row: row["launcher"])
def test_task_keeps_the_contract_of_its_source(row):
    source, task = SOURCE / "tasks/latest" / row["task"], EXPORT / row["task"]
    raw = json.loads((source / "tasks" / f"{row['task_id']}.json").read_text())
    spec = json.loads((task / "tests/infrathon.json").read_text())
    review = json.loads((task / "tests/llm_judge/task.json").read_text())
    config = tomllib.loads((task / "task.toml").read_text())
    for key in ("task_id", "cwd", "submit_paths", "submit_exclude", "version_enumeration"):
        assert spec.get(key) == review.get(key) == raw.get(key), key
    for key in ("eval_cmd", "score_direction", "parser", "selection"):
        assert spec["judge"][key] == raw["judge"][key], key
    # The six-GPU plan of quant-videogen allows more time than its task JSON.
    assert spec["judge"]["eval_timeout"] == (
        11560 if row["launcher"] == "quant-videogen" else raw["judge"]["eval_timeout"])
    private = [raw["judge"].get("private_artifact_path"), *(raw["judge"].get("private_artifact_paths") or [])]
    private = list(dict.fromkeys(p for p in private if p))
    assert spec["judge"].get("private_artifact_paths", []) == private
    # As in SForge, a rejected submission may leave out everything but the primary file.
    primary = raw["judge"].get("private_artifact_path")
    assert spec["judge"].get("optional_private_artifact_paths", []) == [p for p in private if primary and p != primary]
    assert spec["submission"] == {"cooldown_seconds": row["cooldown"], "max_submissions": None}
    assert spec.get("pre_submit_hook") == row["pre_submit_hook"]
    assert config["agent"]["timeout_sec"] == row["budget_hours"] * 3600
    for section, role in ((config["environment"], "work"), (config["verifier"]["environment"], "judge")):
        if row["launcher"] not in ("quant-videogen", "kvpress-kv-eviction-scratch", "kvzip-kv-scoring"):
            limits = raw[role]
            assert (section["cpus"], section["memory_mb"]) == (
                limits["cpu_limit"], int(limits["mem_limit"].removesuffix("g")) * 1024), role
    prompt = (task / "instruction.md").read_text()
    assert raw["work"]["agent_query"].strip() in prompt and prompt.count("Run submissions in the foreground.") == 1
    assert (task / "tests/llm_judge/POLICY.md").read_bytes() == (source / row["policy"]).read_bytes()
    # Judge-only inputs are fetched on the host and never part of a task.
    hidden = {Path(a["path"]).name for a in row["assets"] if a["consumer"].startswith("judge")
              and Path(a["path"]).suffix}
    shipped = {p.name for p in task.rglob("*") if p.is_file() and p.name != "public_edge_cases.json"}
    assert not hidden & shipped
    # The evaluation code shipped for reference is the code in the Judge image.
    manifest = source / "images/judge/protected_hashes.txt"
    recorded = json.loads((task / "tests/port.json").read_text())["protected_sources"]
    lines = [line.split() for line in manifest.read_text().splitlines()
             if line.strip() and not line.startswith("#")] if recorded else []
    assert len(lines) == recorded
    for digest, name in lines:
        role, file = name.split(":")
        path = task / "tests" / {"judge": "judge", "worker": "task_runtime"}[role] / file
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, name


def test_review_code_is_the_recorded_sforge_version(tmp_path):
    recorded = json.loads((REVIEW / "UPSTREAM.json").read_text())["files"]
    assert len(recorded) == 11
    for task in TASKS:
        for name, digest in recorded.items():
            shipped = task / "tests/_infrathon/review" / name
            assert hashlib.sha256(shipped.read_bytes()).hexdigest() == digest, shipped
    # A source tree with a different review module is refused, not exported.
    for name in recorded:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(SOURCE / name, tmp_path / name)
    assert set(recorded) <= {str(path) for path in shared.review_files(tmp_path)}
    with (tmp_path / "sforge/harness/llm_judge/prompt.py").open("a") as stream:
        stream.write("# local edit\n")
    with pytest.raises(ValueError, match="prompt.py differs"):
        shared.review_files(tmp_path)
