"""Catalog, topology and input checks. No Docker engine, models or GPU required."""
from collections import Counter
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tomllib
from types import SimpleNamespace

import pytest
import yaml

from infrathon_runtime import spec
from sforge.harbor import export as exporter
from sforge.harbor.ports import assets as assets_port
from sforge.harbor.ports.solutions import (
    ALFWORLD_ENTRY_SHA256, ALFWORLD_PATCH_SHA256, FP8_REFERENCE_SHA256, LLADA_REFERENCE_SHA256,
    OPCD_ENTRY_SHA256, WAN_PATCH_SHA256, alfworld_entry, fp8_reference, llada_reference, opcd_entry,
)

from _harbor_support import EXTRAS, LMCACHE, REPO, SOURCE, TASKS

dotenv_values = pytest.importorskip("dotenv").dotenv_values
PORTS = {json.loads(f.read_text())["launcher"]: f.parent.parent
         for f in sorted(TASKS.glob("*/tests/port.json"))}


def load(name, folder=None):
    """A host-side helper: from an exported task, or from the extras only some tasks get."""
    folder = folder or next(d for d in (TASKS / LMCACHE / "tests", EXTRAS) if (d / (name + ".py")).is_file())
    module_spec = importlib.util.spec_from_file_location(name, folder / (name + ".py"))
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module


def test_asset_helper_is_the_infrathon_script_with_checked_changes(tmp_path):
    original = (SOURCE / assets_port.SCRIPT).read_text()
    changed = assets_port.helper(SOURCE).decode()
    for task in PORTS.values():
        assert (task / "tests/upstream_assets.py").read_text() == changed
    for old, new in reversed(assets_port.CHANGES):
        changed = changed.replace(new, old)
    assert changed == original
    copy = tmp_path / assets_port.SCRIPT
    copy.parent.mkdir(parents=True)
    copy.write_text(original.replace("def check(task", "def verify(task"))
    with pytest.raises(ValueError, match="assets.py changed"):
        assets_port.helper(tmp_path)


def test_larger_model_cache_of_the_user_is_accepted(tmp_path, monkeypatch):
    assets = load("upstream_assets")
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "config.json").write_text("{}")
    digest = assets.tree_digest(snapshot, follow_symlinks=True)
    (snapshot / "model.safetensors").write_bytes(b"not needed by the task")
    asset = {"source": {"kind": "hf", "layout": "flat", "allow_patterns": ["*.json"]}, "path": "public/model/",
             "sha256": digest}
    monkeypatch.setattr(assets, "load_manifest", lambda _: {"assets": [asset]})
    monkeypatch.setattr(assets, "_hf_snapshot", lambda _: snapshot)
    assets.fetch("test", tmp_path / "assets")
    assert [p.name for p in (tmp_path / "assets/test/public/model").iterdir()] == ["config.json"]


@pytest.mark.parametrize("source", [{"kind": "infrathon-dataset"}, {"kind": "hf", "layout": "flat"}])
def test_restage_unreadable_public_cache_links(tmp_path, monkeypatch, source):
    assets = load("upstream_assets")
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    blob = tmp_path / "blob"
    blob.write_bytes(b"model")
    blob.chmod(0o400)
    (snapshot / "weights").symlink_to(blob)
    config = snapshot / "config"
    config.write_bytes(b"config")
    config.chmod(0o644)
    asset = {"source": source, "path": "public/model/",
             "sha256": assets.tree_digest(snapshot, follow_symlinks=True)}
    monkeypatch.setattr(assets, "load_manifest", lambda _: {"assets": [asset]})
    monkeypatch.setattr(assets, "_hf_snapshot", lambda _: snapshot)
    monkeypatch.setattr(assets, "_download", lambda *_: snapshot)
    monkeypatch.delenv("INFRATHON_ASSETS_SOURCE", raising=False)
    root = tmp_path / "assets"
    target = root / "test/public/model"
    target.mkdir(parents=True)
    os.link(blob, target / "weights")
    os.link(config, target / "config")
    assert "readable" in " ".join(assets.check("test", root, full=True))
    assert (target / "weights").samefile(blob)
    assets.fetch("test", root)
    assert assets.check("test", root, full=True) == []
    assert (target / "weights").stat().st_mode & 0o777 == 0o644
    assert not (target / "weights").samefile(blob)
    assert (target / "config").samefile(config)
    assert blob.stat().st_mode & 0o777 == 0o400

    private = tmp_path / "private"
    assets._install_tree(snapshot, private, asset["sha256"], judge_only=True, follow_symlinks=True)
    assert private.stat().st_mode & 0o777 == 0o700
    assert (private / "weights").stat().st_mode & 0o777 == 0o600
    assert not (private / "weights").samefile(blob)


@pytest.mark.parametrize("blocked", ["root", "subdir", "file"])
def test_restage_judge_inputs_marked_readable(tmp_path, monkeypatch, blocked):
    """A digest hit cannot prove another UID can read the mounted tree."""
    assets = load("upstream_assets")
    source = tmp_path / "source"
    folder = source / "layer"
    folder.mkdir(parents=True)
    blob = folder / "weights"
    blob.write_bytes(b"fixture")
    blob.chmod(0o600)
    entry = {"source": {"kind": "infrathon-dataset"}, "path": "judge/layers/",
             "sha256": assets.tree_digest(source), "readable": True}
    private = {**entry, "path": "judge/private/"}
    del private["readable"]
    monkeypatch.setattr(assets, "load_manifest", lambda _: {"assets": [entry, private]})
    monkeypatch.setattr(assets, "_download", lambda *_: source)
    monkeypatch.delenv("INFRATHON_ASSETS_SOURCE", raising=False)
    root = tmp_path / "cache"
    assets.fetch("test", root)
    data = root / "test/judge/layers"
    secret = root / "test/judge/private"
    assert not assets.check("test", root)
    target = {"root": data, "subdir": data / "layer", "file": data / "layer/weights"}[blocked]
    target.chmod(0o700 if target.is_dir() else 0o600)
    for full in (False, True):
        issue, = assets.check("test", root, full=full)
        assert "readable" in issue and str(target) in issue
    assets.fetch("test", root)
    assert not assets.check("test", root, full=True)
    assert target.stat().st_mode & (0o001 if target.is_dir() else 0o004)
    assert not (data / "layer/weights").samefile(blob)
    assert blob.stat().st_mode & 0o777 == 0o600
    assert secret.stat().st_mode & 0o777 == 0o700
    assert (secret / "layer/weights").stat().st_mode & 0o777 == 0o600


def cli(*args):
    return subprocess.run([sys.executable, "-m", "sforge.harbor", *args],
                          cwd=REPO, text=True, capture_output=True, timeout=120)


def files(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*")
            if p.is_file() and "__pycache__" not in p.parts}


def test_cli_lists_every_task_and_exports_by_either_name(tmp_path):
    listed = cli("list")
    assert listed.returncode == 0 and listed.stdout.strip().splitlines()[-1] == "25 tasks"
    assert len(PORTS) == 25 and all(name in listed.stdout for name in PORTS)
    task = PORTS["standalone-fp8"]
    by_alias, by_name = tmp_path / "alias", tmp_path / "name"
    assert cli("export", "--out", by_alias, "--task", "standalone-fp8").returncode == 0
    assert cli("export", "--out", by_name, "--task", task.name).returncode == 0
    assert [p.name for p in by_alias.iterdir()] == [task.name]
    assert files(by_alias) == files(by_name) == {f"{task.name}/{k}": v for k, v in files(task).items()}
    unknown = cli("export", "--out", tmp_path / "other", "--task", "../")
    assert unknown.returncode != 0 and "Unknown task" in unknown.stderr
    assert not (tmp_path / "other").exists()


def test_cli_check_reports_edits_and_never_overwrites_foreign_folders(tmp_path):
    out = tmp_path / "out"
    assert cli("export", "--out", out, "--task", "lmcache-kv-transfer").returncode == 0
    assert files(out / LMCACHE) == files(TASKS / LMCACHE)
    assert cli("export", "--out", out, "--task", "lmcache-kv-transfer", "--check").returncode == 0
    readme = out / LMCACHE / "README.md"
    edited = readme.read_bytes() + b"local note\n"
    readme.write_bytes(edited)
    (out / LMCACHE / "tests/left-over.py").write_text("pass\n")
    checked = cli("export", "--out", out, "--task", "lmcache-kv-transfer", "--check")
    assert checked.returncode != 0
    assert f"{LMCACHE}/README.md" in checked.stderr and "unexpected file" in checked.stderr
    assert readme.read_bytes() == edited
    foreign = tmp_path / "foreign" / PORTS["standalone-fp8"].name
    (foreign / "tests").mkdir(parents=True)
    (foreign / "notes.txt").write_text("mine\n")
    refused = cli("export", "--out", foreign.parent, "--task", "standalone-fp8")
    assert refused.returncode != 0 and "unmanaged" in refused.stderr
    assert sorted(p.name for p in foreign.iterdir()) == ["notes.txt", "tests"]


@pytest.mark.parametrize("alias", PORTS)
def test_build_paths_are_task_scoped_even_in_epoch_dated_archives(alias):
    task = PORTS[alias]
    task_id = json.loads((task / "tests/infrathon.json").read_text())["task_id"]
    scope = Path("_infrathon/tasks") / task_id
    for folder, source, destination in (
        ("environment", "client.json", "/opt/infrathon/client.json"),
        ("tests", "infrathon.json", "/opt/infrathon/task.json"),
        ("tests", "llm_judge/task.json", "/opt/infrathon/review/task/task.json"),
        ("tests", "llm_judge/POLICY.md", "/opt/infrathon/review/task/llm_judge/POLICY.md"),
    ):
        root = task / folder
        canonical = root / ("_infrathon" if folder == "environment" else "") / source
        assert (root / scope / source).read_bytes() == canonical.read_bytes()
        copies = [line for line in (root / "Dockerfile").read_text().splitlines()
                  if line.startswith("COPY ") and line.endswith(" " + destination)]
        assert copies == [f"COPY {scope / source} {destination}"]
    for folder, names in (("environment", ("main", "judge", "reviewer")), ("tests", ("main",))):
        services = yaml.safe_load((task / folder / "docker-compose.yaml").read_text())["services"]
        for name in names:
            assert services[name]["environment"]["INFRATHON_EXPECTED_TASK"] == task_id


def test_full_export_keeps_foreign_dataset_files_and_reports_old_tasks(tmp_path):
    for name, text in (("LICENSE", "mine\n"), ("dataset.toml", '[dataset]\nname = "me/mine"\n'), ("README.md", "mine\n")):
        out = tmp_path / name.replace(".", "-")
        out.mkdir()
        (out / name).write_text(text)
        with pytest.raises(ValueError, match="Refusing to overwrite"):
            exporter.export(out, source=SOURCE)
        assert (out / name).read_text() == text and len(list(out.iterdir())) == 1
    old = tmp_path / "old/renamed-task"
    old.mkdir(parents=True)
    (old / "task.toml").touch()
    _, changes = exporter.export(old.parent, source=SOURCE, check=True)
    assert "unexpected file: renamed-task/task.toml" in changes


def test_fp8_index_adjustment_is_pinned_and_reversible():
    task = PORTS["standalone-fp8"]
    info = json.loads((task / "tests/port.json").read_text())["oracle"]["files"]["kernel_v001.py"]
    assert info["upstream_sha256"] == FP8_REFERENCE_SHA256
    assert info["sha256"] == "82cfcf6c37b9e2c5ed0d4d119d1e875a7e16298cea0dbe87bfcefeafec6cb3d3"
    adjusted = (task / "solution/kernel_v001.py").read_bytes()
    original = adjusted
    for prefix in (b"group = tl.program_id(axis=1)",
                   b"previous_end = tl.load(metadata_ptr + group - 1, mask=group > 0, other=0)"):
        original = original.replace(prefix + b".to(tl.int64)", prefix)
    assert fp8_reference(original) == adjusted
    with pytest.raises(ValueError, match="changed upstream"):
        fp8_reference(original + b"\n")


def test_llada_preserves_the_upstream_control_and_records_the_fallback():
    task = PORTS["llada-h100"]
    filename = "solutions--decoder_v001--candidate.py"
    info = json.loads((task / "tests/port.json").read_text())["oracle"]["files"][filename]
    assert info["upstream_sha256"] == LLADA_REFERENCE_SHA256
    assert info["source"] == "host_reference/corrected_decoder/candidate.py"
    candidate = (task / "solution" / filename).read_bytes()
    assert hashlib.sha256(candidate).hexdigest() == info["sha256"]
    assert info["sha256"] == "f2154053bab21899dda7f9a0a88702ea3569cd82351ba0fb87ea9bc5d237b849"
    with pytest.raises(ValueError, match="changed upstream"):
        llada_reference(candidate)


def test_alfworld_only_removes_post_sampling_truncation():
    task = PORTS["miles-alfworld"]
    info = json.loads((task / "tests/port.json").read_text())["oracle"]["files"]["task_entry.py"]
    assert info["upstream_sha256"] == ALFWORLD_ENTRY_SHA256
    entry = (task / "solution/task_entry.py").read_bytes()
    assert b'"--max-seq-len"' not in entry
    assert b'"--rollout-max-response-len", str(c["max_turn_tokens"])' in entry
    tito = b'"--tito-model", "qwen3",'
    assert alfworld_entry(entry.replace(tito, tito + b' "--max-seq-len", "24576",')) == entry
    with pytest.raises(ValueError, match="changed upstream"):
        alfworld_entry(entry)


def test_opcd_entry_and_custom_loss_are_packaged_and_pinned():
    task = PORTS["miles-opcd"]
    source = (task / "solution/upstream_entry.py").read_bytes()
    assert hashlib.sha256(source).hexdigest() == OPCD_ENTRY_SHA256
    entry = (task / "solution/task_entry.py").read_text()
    assert opcd_entry(source).rstrip() == entry.rstrip()
    assert "config.opcd_loss.loss_function" in entry and '"--calculate-per-token-loss"' in entry
    assert entry.count('"--no-save-optim"') == 1 and '"--optimizer", "adam"' in entry
    assert "--debug-disable-optimizer" not in entry
    assert '"--train-env-vars"' in entry and '"--opcd-context-file"' not in entry
    with pytest.raises(ValueError, match="changed upstream"):
        opcd_entry(source + b"\n")
    row = json.loads((task / "tests/port.json").read_text())["oracle"]["files"]["opcd_loss.py"]
    assert row["origin"] == "harbor" and row["target"] == "config/opcd_loss.py"
    assert (task / "solution/opcd_loss.py").read_bytes() == (REPO / row["source"]).read_bytes()


def test_alfworld_worker_patch_follows_the_pinned_reference():
    task = PORTS["miles-alfworld"]
    base, = (task / "solution").glob("alfworld-reference-*.patch")
    assert hashlib.sha256(base.read_bytes()).hexdigest() == ALFWORLD_PATCH_SHA256
    fix = task / "solution/alfworld-workers.patch"
    row = json.loads((task / "tests/port.json").read_text())["oracle"]["files"][fix.name]
    assert row["origin"] == "harbor" and row["target"] is None
    assert (REPO / row["source"]).read_bytes() == fix.read_bytes()
    applied = (task / "solution/solve.sh").read_text()
    assert applied.index(base.name) < applied.index(fix.name) < applied.index("sforge-submit")


def test_wan_offload_patch_follows_both_hardware_variants():
    task = PORTS["miles-diffusion-wan"]
    base = task / "solution/miles_diffusion_wan.patch"
    assert hashlib.sha256(base.read_bytes()).hexdigest() == WAN_PATCH_SHA256
    fix = task / "solution/wan-host-memory.patch"
    row = json.loads((task / "tests/port.json").read_text())["oracle"]["files"][fix.name]
    assert row["origin"] == "harbor" and row["target"] is None
    assert (REPO / row["source"]).read_bytes() == fix.read_bytes()
    assert hashlib.sha256(fix.read_bytes()).hexdigest() == row["sha256"]
    script = (task / "solution/solve.sh").read_text()
    assert script.index("miles_diffusion_wan_h100_80g.patch") < script.index("\nfi\n") < script.index(fix.name)
    assert script.index(fix.name) < script.index("sforge-submit")
    assert fix.read_text().count("diff --git ") == 1 and "+++ b/miles/backends/fsdp_utils/actor.py" in fix.read_text()


@pytest.mark.parametrize("alias", ["quant-videogen", *sorted(a for a in PORTS if a.startswith("miles-"))])
def test_memory_intensive_roles_have_no_extra_swap(alias):
    task = PORTS[alias]
    resources = tomllib.loads((task / "task.toml").read_text())
    for folder, role, section in (("environment", "main", "environment"),
                                  ("environment", "judge", "verifier"),
                                  ("tests", "main", "verifier")):
        services = yaml.safe_load((task / folder / "docker-compose.yaml").read_text())["services"]
        resource = resources["verifier"]["environment"] if section == "verifier" else resources[section]
        assert services[role]["memswap_limit"] == f"{resource['memory_mb'] // 1024}g"
        if role == "judge":
            assert services[role]["memswap_limit"] == services[role]["deploy"]["resources"]["limits"]["memory"]
        assert all("memswap_limit" not in services.get(name, {}) for name in ("reviewer", "review-egress"))


@pytest.mark.parametrize("alias", PORTS)
def test_released_port(alias):
    task = PORTS[alias]
    record = json.loads((task / "tests/port.json").read_text())
    config = tomllib.loads((task / "task.toml").read_text())
    contract = spec.parse_spec(json.loads((task / "tests/infrathon.json").read_text()))
    assert record["slug"] == task.name
    assert re.fullmatch("[a-f0-9]{40}", record["upstream"])
    for field, folder in (("work_image", "environment"), ("judge_image", "tests")):
        image = record[field]
        assert re.fullmatch("infrathon/infrathon@sha256:[a-f0-9]{64}", image)
        assert "FROM " + image + " AS " in (task / folder / "Dockerfile").read_text()
    for name, info in record["oracle"]["files"].items():
        assert Path(name).name == name
        assert hashlib.sha256((task / "solution" / name).read_bytes()).hexdigest() == info["sha256"]
    assert config["agent"]["timeout_sec"] == 3600 * record["budget_hours"]
    if contract.gpu.required:
        assert contract.gpu.idle_memory_mib == 128
    assert config["verifier"]["timeout_sec"] > contract.judge.eval_timeout
    assert config["metadata"]["score_direction"] == contract.judge.score_direction
    assert config["metadata"]["infrathon_task_id"] == contract.task_id
    assert (contract.judge.score_direction == "minimize") == (alias == "flash-kmeans")
    assert contract.cooldown_seconds == (1800 if alias in ("kvpress-kv-eviction-scratch",
                                                            "eagle3-spec-decode") else 300)
    if alias == "quant-videogen":
        assert contract.judge.eval_timeout == 11560
        env = yaml.safe_load((task / "environment/docker-compose.yaml").read_text())
        verifier = yaml.safe_load((task / "tests/docker-compose.yaml").read_text())
        limits = env["services"]["judge"]["deploy"]["resources"]["limits"]
        assert limits["pids"] == verifier["services"]["main"]["pids_limit"] == 2048
        assert (limits["cpus"], limits["memory"]) == ("32", "448g")
    if alias == "flash-kmeans":
        assert contract.judge.invalid_reward > 1e20
    for script, enabled in (("miles_runner", alias.startswith("miles-")),
                            ("host_runner", alias in {"minference-v3", "concurrent-serving"}),
                            ("judge_start", alias in {"llada-h100", "eagle3-spec-decode"})):
        assert (task / "tests" / (script + ".py")).is_file() == enabled
    for harness in ("codex", "claude-code"):
        template = yaml.safe_load((task / f"tests/configs/{harness}.yaml").read_text())
        assert template["schema_version"] == 2
        assert template["tasks"] == [{"path": "."}]
        assert template["agents"][0]["name"] == harness


@pytest.mark.parametrize("alias", [a for a in PORTS if a.startswith("miles-")])
def test_miles_ray_object_store_fits_in_file_limit(alias):
    task = PORTS[alias]
    shm_gib = 128 if alias == "miles-diffusion-wan" else 64
    for folder, role in (("environment", "main"), ("environment", "judge"), ("tests", "main")):
        service = yaml.safe_load((task / folder / "docker-compose.yaml").read_text())["services"][role]
        assert service["shm_size"] == f"{shm_gib}g"
        assert service["ulimits"]["fsize"] == shm_gib * 1024**3
        assert service["ulimits"]["core"] == 0
        pids = (service["deploy"]["resources"]["limits"]["pids"] if role == "judge"
                else service["pids_limit"])
        assert pids == 8192


def test_alfworld_judges_have_room_for_the_training_run():
    task = PORTS["miles-alfworld"]
    config = yaml.safe_load((task / "environment/docker-compose.yaml").read_text())
    verifier = yaml.safe_load((task / "tests/docker-compose.yaml").read_text())
    assert "size=8g" in config["volumes"]["infrathon-work-tmp"]["driver_opts"]["o"].split(",")
    assert config["services"]["judge"]["deploy"]["resources"]["limits"]["memory"] == "256g"
    for role in (config["services"]["judge"], verifier["services"]["main"]):
        mount, = [slot for slot in role["tmpfs"] if slot.startswith("/tmp:")]
        assert mount == "/tmp:exec,nosuid,nodev,size=64g,mode=1777"
        assert role["shm_size"] == "64g"


@pytest.mark.parametrize("alias", [a for a in PORTS if a.startswith("miles-")])
def test_miles_judges_keep_an_isolated_network_and_local_hostname(alias):
    task = PORTS[alias]
    config = tomllib.loads((task / "task.toml").read_text())
    assert config["verifier"]["environment"]["network_mode"] == "no-network"
    agent = yaml.safe_load((task / "environment/docker-compose.yaml").read_text())
    final = yaml.safe_load((task / "tests/docker-compose.yaml").read_text())
    judge = agent["services"]["judge"]
    for service in (judge, final["services"]["main"]):
        # An implicit network would let Harbor attach the egress sidecar.
        # Docker cannot set a hostname on a shared network namespace.
        assert service.get("network_mode") == "none"
        assert "networks" not in service
        assert service["hostname"] == judge["hostname"]
        assert service["extra_hosts"] == [judge["hostname"] + ":127.0.0.1"]


@pytest.mark.parametrize(("alias", "size_gib"), [
    ("kvpress-kv-eviction-scratch", 16),
    ("kvzip-kv-scoring", 40),
    ("sdv2-pipeline", 32),
])
def test_judge_handoff_fits_in_bounded_tmpfs(alias, size_gib):
    task = PORTS[alias]
    for folder, service in (("environment", "judge"), ("tests", "main")):
        config = yaml.safe_load((task / folder / "docker-compose.yaml").read_text())
        mounts = config["services"][service]["tmpfs"]
        tmp, = [m for m in mounts if m.startswith("/tmp:")]
        options = set(tmp.split(":", 1)[1].split(","))
        assert {f"size={size_gib}g", "nosuid", "nodev", "mode=1777"} <= options
        assert len([opt for opt in options if opt.startswith("size=")]) == 1
    agent = yaml.safe_load((task / "environment/docker-compose.yaml").read_text())
    assert not any(m.startswith("/tmp:") for m in agent["services"]["main"]["tmpfs"])


@pytest.mark.parametrize("alias", PORTS)
def test_input_volume_does_not_expose_parent_of_verified_tree(alias):
    task = PORTS[alias]
    manifest = json.loads((task / "tests/assets_manifest.json").read_text())
    paths = {item["path"].rstrip("/") for item in manifest["assets"]}
    for entry in json.loads((task / "tests/port.json").read_text())["inputs"]:
        if entry["root"] != "asset":
            continue
        for hardware in ("h100-94gb-400w", "h100-80gb-700w"):
            path = entry["path"].replace("{hardware}", hardware)
            assert path in paths or not any(p.startswith(path + "/") for p in paths), path


def test_sd35_mounts_only_the_verified_model_roots_for_both_roles():
    task = PORTS["miles-diffusion-opd"]
    manifest = json.loads((task / "tests/assets_manifest.json").read_text())
    expected = {
        "public/models/sd35m/stable-diffusion-3.5-medium": "/models/sd35m/stable-diffusion-3.5-medium",
        "public/models/teachers/DiffusionOPD-38686355": "/models/teachers",
        "public/scorers/PickScore_v1": "/models/scorers/PickScore_v1",
        "public/scorers/CLIP-ViT-H-14-processor": "/models/scorers/CLIP-ViT-H-14-processor",
    }
    assert {item["path"].rstrip("/") for item in manifest["assets"]
            if item["consumer"] == "work+judge"} == set(expected)
    inputs = json.loads((task / "tests/port.json").read_text())["inputs"]
    both = [item for item in inputs if item["roles"] == ["work", "judge"]]
    assert len(both) == len(expected) and {x["path"]: x["target"] for x in both} == expected
    assert [x["path"] for x in inputs if x["roles"] == ["judge"]] == ["judge/private"]


@pytest.mark.parametrize("alias", PORTS)
def test_only_role_specific_read_only_inputs(alias):
    task = PORTS[alias]
    record = json.loads((task / "tests/port.json").read_text())
    for folder in ("environment", "tests"):
        config = yaml.safe_load((task / folder / "docker-compose.yaml").read_text())
        for name, service in config["services"].items():
            role = {("environment", "main"): "work", ("environment", "judge"): "judge",
                    ("tests", "main"): "judge"}.get((folder, name))
            assert not service.get("privileged")
            assert "docker.sock" not in json.dumps(service)
            mounts = [m for m in service.get("volumes", [])
                      if isinstance(m, dict) and m.get("source", "").startswith("input-")]
            assert len(mounts) == sum(role in item["roles"] for item in record["inputs"])
            for mount in mounts:
                external = config["volumes"][mount["source"]]
                assert external["external"] is True
                assert mount["type"] == "volume" and mount["read_only"] is True
                assert mount["volume"]["nocopy"] is True
                item, = [item for item in record["inputs"] if item["variable"] + ":-" in external["name"]]
                assert role in item["roles"] and item["target"] == mount["target"]
                if role == "work":
                    assert item["root"] != "bridge"
                    if "judge" in Path(item["path"]).parts:
                        assert item["path"] == "judge/tldr_gkd_v1/public"
            if record.get("private_session"):
                session = [s for s in service.get("secrets", []) if s["source"] == "judge-session"]
                assert bool(session) == (role == "judge")


@pytest.fixture
def setup(monkeypatch):
    monkeypatch.setitem(sys.modules, "prepare_assets", SimpleNamespace())
    return load("port_setup")


def test_gpu_plans_and_partially_shared_devices(setup):
    plans = [json.loads((task / "tests/port.json").read_text())["gpus"] for task in PORTS.values()]
    assert Counter(p["mode"] for p in plans) == {"optional": 19, "separate": 4, "shared": 1, "backend": 1}
    for plan in plans:
        devices = setup.gpu_settings(lambda _, default: default, plan)
        work, judge = (set(v for k, v in devices.items() if role in k) for role in ("WORK", "JUDGE"))
        assert len(work) == plan["work"] and len(judge) == plan["judge"]
        if plan["mode"] == "separate":
            assert not work & judge
        else:
            assert work == judge
    for mode, work, judge in (("optional", "1,2", "2,3"), ("optional", "1,1", "2,3"),
                              ("separate", "1,2", "1,2"), ("optional", "0,-1", "0,1")):
        values = iter([work, judge])
        with pytest.raises(ValueError):
            setup.gpu_settings(lambda *_: next(values), dict(work=2, judge=2, mode=mode))


def test_opcd_external_tree_is_optional_for_oracle(setup, tmp_path, monkeypatch):
    monkeypatch.setattr(setup.inputs, "PORT", dict(launcher="miles-opcd"), raising=False)
    monkeypatch.delenv("INFRATHON_OPCD_REFERENCE", raising=False)
    assert setup.oracle_args() == []
    monkeypatch.setenv("INFRATHON_OPCD_REFERENCE", str(tmp_path))
    assert setup.oracle_args() == ["--extra-docker-compose", str(Path("tests/configs/opcd-oracle.yaml").resolve())]
    monkeypatch.setattr(setup.inputs, "PORT", dict(launcher="miles-alfworld"))
    assert setup.oracle_args() == []


def test_opcd_requires_the_reference_loss_in_addition_to_the_entry(setup, tmp_path):
    (tmp_path / "config").mkdir()
    loss = tmp_path / "repo/miles/backends/training_utils/loss_hub/opcd.py"
    loss.parent.mkdir(parents=True)
    with pytest.raises(ValueError, match="loss_hub"):
        setup.opcd_reference(str(tmp_path))
    loss.touch()
    assert setup.opcd_reference(str(tmp_path)) == tmp_path
    loss.unlink()
    loss.symlink_to(__file__)
    with pytest.raises(ValueError):
        setup.opcd_reference(str(tmp_path))


@pytest.mark.parametrize("alias", PORTS)
def test_reviewed_command_from_each_task(monkeypatch, tmp_path, capsys, alias):
    """Exercise actual downloaded wizards with synthetic keys and no real provisioning."""
    task = PORTS[alias]
    record = json.loads((task / "tests/port.json").read_text())
    monkeypatch.chdir(task)
    monkeypatch.setenv("HOME", str(tmp_path))
    # Each real wizard has its own process. Record even absent modules so
    # pytest restores the import state after the first parametrized task.
    for key in ("port_setup", "prepare_assets", "upstream_assets", "input_volumes", "decoder_setup"):
        monkeypatch.setitem(sys.modules, key, None)
        del sys.modules[key]
    monkeypatch.syspath_prepend(str(task / "tests"))
    wizard = load("setup_run", task / "tests")
    values = {"INFRATHON_ASSETS_ROOT": str(tmp_path), "INFRATHON_HARDWARE": "h100-94gb-400w"}
    monkeypatch.setattr(wizard.port_setup, "settings", lambda *args: dict(values))
    monkeypatch.setitem(sys.modules, "decoder_setup", SimpleNamespace(prepare=lambda *_: {}))
    commands = []
    monkeypatch.setattr(wizard, "check", commands.append)
    answers = iter(["https://example.com/claude", "bearer", "", "worker-model", "high",
                    "1", "api", "https://example.org/v1", "", "review-model", "xhigh"])
    credentials = iter(["private-worker-fixture", "private-review-fixture"])
    monkeypatch.setattr("builtins.input", lambda *_: next(answers))
    monkeypatch.setattr(wizard.getpass, "getpass", lambda *_: next(credentials))
    command = wizard.configure("claude-code")
    assert not list(answers) and not list(credentials)
    native = command[command.index("harbor"):]
    assert commands == [native + ["--dry-run"]]
    runner = {"minference-v3": "host", "concurrent-serving": "host"}.get(alias, "miles" if "miles-" in alias else None)
    launcher = [sys.executable, f"tests/{runner}_runner.py"] if runner else []
    assert command == launcher + native and all(Path(p).is_file() for p in launcher)
    job_file, env_file = Path(native[3]), Path(native[5])
    assert job_file.parent == env_file.parent and env_file.parent.is_relative_to(tmp_path)
    assert not env_file.stat().st_mode & 0o077
    job, env = yaml.safe_load(job_file.read_text()), dotenv_values(env_file)
    assert job["agents"][0]["name"] == "claude-code"
    assert job["agents"][0]["base_url"] == "https://example.com/claude"
    assert job["agents"][0]["model_name"] == "anthropic/worker-model"
    assert job["agents"][0]["kwargs"]["reasoning_effort"] == "high"
    assert env["ANTHROPIC_AUTH_TOKEN"] == "private-worker-fixture"
    assert env["SFORGE_LLM_JUDGE_AGENT"] == "codex"
    assert env["SFORGE_LLM_JUDGE_MODE"] == "enforce"
    assert env["SFORGE_LLM_JUDGE_ON_ERROR"] == "block"
    assert env["SFORGE_LLM_JUDGE_MODEL"] == "review-model"
    assert env["SFORGE_LLM_JUDGE_REASONING_EFFORT"] == "xhigh"
    assert env["SFORGE_LLM_JUDGE_API_BASE_URL"] == "https://example.org/v1"
    reviewer_key = Path(env["SFORGE_LLM_JUDGE_API_KEY_FILE"])
    assert reviewer_key.read_text().strip() == "private-review-fixture"
    assert not reviewer_key.stat().st_mode & 0o077
    assert "private-review-fixture" not in env_file.read_text()
    assert "-fixture" not in capsys.readouterr().out + job_file.read_text() + str(command)
    if record.get("private_session"):
        session = Path(env["INFRATHON_JUDGE_SESSION"])
        assert not session.stat().st_mode & 0o077
        private = json.loads(session.read_text())
        assert private["task"] == json.loads((task / "tests/infrathon.json").read_text())["task_id"]
        assert private["secret"] not in job_file.read_text() + env_file.read_text()
    # The reference solution starts the same way, without a review.
    command = wizard.configure("oracle")
    native = command[command.index("harbor"):]
    assert command == launcher + native and commands[-1] == native + ["--dry-run"]
    assert native[:6] == ["harbor", "run", "-p", ".", "-a", "oracle"]
    env = dotenv_values(native[native.index("--env-file") + 1])
    assert env["SFORGE_LLM_JUDGE_MODE"] == "off" and "SFORGE_LLM_JUDGE_MODEL" not in env
    assert ("INFRATHON_JUDGE_SESSION" in env) == bool(record.get("private_session"))


def test_external_volume_reuse_requires_a_verified_mapping(tmp_path, monkeypatch):
    mounts = load("input_volumes")
    calls = []

    def docker(*args):
        calls.append(args)
        if args[1] == "create":
            return args[-1]
        return json.dumps([{"Driver": "local", "Options": {}, "Labels": {}}])

    monkeypatch.setattr(mounts, "docker", docker)
    with pytest.raises(ValueError, match="Conflicting"):
        mounts.volume(tmp_path, "example")
    assert [args[1] for args in calls] == ["create", "inspect"]
    assert "o=bind,ro" in calls[0]
    with pytest.raises(ValueError):
        mounts.volume("/", "example")
    assert len(calls) == 2


def test_model_mount_resolves_shared_blobs_and_pins_only_one_revision(tmp_path, monkeypatch):
    mounts = load("input_volumes")
    assets = load("upstream_assets")
    monkeypatch.setitem(sys.modules, "upstream_assets", assets)
    cache, root = tmp_path / "hub", tmp_path / "task-assets"
    monkeypatch.setenv("HF_HUB_CACHE", str(cache))
    repo, revision = "models--example--model", "a" * 40
    original = cache / repo
    snapshot = original / "snapshots" / revision
    snapshot.mkdir(parents=True)
    (original / "refs").mkdir()
    (original / "refs/main").write_text("b" * 40)
    (original / "snapshots" / ("b" * 40)).mkdir()
    public = snapshot / "config"
    public.write_bytes(b"config")
    public.chmod(0o644)
    shared = cache / "blobs/ab/abcdef"
    shared.parent.mkdir(parents=True)
    shared.write_bytes(b"weights")
    shared.chmod(0o400)
    (original / "blobs").mkdir()
    (original / "blobs/object").symlink_to("../../blobs/ab/abcdef")
    (snapshot / "weights").symlink_to("../../blobs/object")
    asset = dict(path="public/model/", sha256=assets.tree_digest(snapshot, follow_symlinks=True),
                 source=dict(kind="hf", repo_type="model", repo_id="example/model", revision=revision))
    monkeypatch.setattr(assets, "load_manifest", lambda _: {"assets": [asset]})
    monkeypatch.setattr(mounts, "volume", lambda source, scope: source)
    port = dict(slug="task", inputs=[dict(root="hf", path=repo, target="/model", variable="VOL")])
    original_settings = dict(INFRATHON_ASSETS_ROOT=str(root), HF_HUB_CACHE=str(cache), INFRATHON_HARDWARE="test")
    settings = dict(original_settings)
    mounts.provision(port, settings)
    mounted = settings["VOL"]
    assert mounted.resolve().is_relative_to(root)
    assert mounted == Path(settings["HF_HUB_CACHE"]) / repo
    assert (mounted / "refs/main").read_text() == revision
    assert list((mounted / "snapshots").iterdir()) == [mounted / "snapshots" / revision]
    model = mounted / "snapshots" / revision
    assert assets.tree_digest(model) == asset["sha256"]
    assert (model / "config").samefile(public)
    assert (model / "weights").stat().st_mode & 0o004
    assert shared.stat().st_mode & 0o777 == 0o400
    assert (original / "refs/main").read_text() == "b" * 40
    monkeypatch.setattr(assets, "_install_tree", lambda *a, **kw: pytest.fail("unexpected reinstallation"))
    mounts.provision(port, original_settings)
    assert original_settings["VOL"] == mounted
    (model / "weights").unlink()
    (model / "weights").symlink_to(shared)
    with pytest.raises((ValueError, assets.AssetError), match="symlink|invalid"):
        mounts.provision(port, settings)


def test_symlink_cannot_expose_another_cache(tmp_path, monkeypatch):
    mounts = load("input_volumes")
    monkeypatch.setattr(mounts, "docker", lambda *_: pytest.fail("unexpected Docker call"))
    (tmp_path / "task").mkdir()
    (tmp_path / "task" / "model").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="escapes"):
        mounts.provision(dict(slug="task", inputs=[dict(root="asset", path="model", target="/model")]),
                         dict(INFRATHON_ASSETS_ROOT=tmp_path, HF_HUB_CACHE=tmp_path, INFRATHON_HARDWARE="test"))


def test_export_reads_its_pinned_release_from_the_enclosing_repository(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    (repo / "sforge/harbor").mkdir(parents=True)
    (repo / "tasks").mkdir()
    (repo / "tasks/marker.txt").write_text("pinned\n")

    def git(*args):
        return subprocess.check_output(["git", "-C", repo, "-c", "user.name=Infrathon test",
                                        "-c", "user.email=fixture@example.invalid", *args], text=True).strip()

    git("init", "--quiet")
    git("add", "-A")
    git("commit", "--quiet", "-m", "release")
    monkeypatch.setattr(exporter, "RELEASE", git("rev-parse", "HEAD"))
    monkeypatch.setattr(exporter, "HERE", repo / "sforge/harbor")
    # Later edits to the source, committed or not, are not part of the pinned release.
    (repo / "tasks/marker.txt").write_text("later\n")
    assert (exporter.pinned_source() / "tasks/marker.txt").read_text() == "pinned\n"
    monkeypatch.setattr(exporter, "RELEASE", "0" * 40)
    with pytest.raises(ValueError, match="not in this checkout"):
        exporter.pinned_source()
