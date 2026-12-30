"""KVBench operator guards. These tests never connect to Docker or vLLM."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import yaml

from _harbor_support import TASKS

TASK = TASKS / "concurrent-agent-serving-optimizer-qwen36-swe192-v24"


def module(monkeypatch, name):
    spec = importlib.util.spec_from_file_location(name, TASK / "tests" / f"{name}.py")
    result = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, result)
    spec.loader.exec_module(result)
    return result


def test_remote_backend_build_preserves_strict_failures_and_upstream_files(tmp_path, monkeypatch):
    helper = module(monkeypatch, "serving_build")
    root = tmp_path / "trusted upstream"
    root.mkdir()
    path = root / "scripts/build_images.sh"
    path.parent.mkdir()
    source = b'''set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
test "$SKIP_BACKEND_IMAGE" = 1
test "$INFRATHON_PULL" = 1
test "$PWD" = "$INFRATHON_SERVING_ROOT"
test "$SCRIPT_DIR" = "$PWD/scripts"
test ! -e fail || exit 7
backend_id="$(docker image inspect --format '{{.Id}}' "${BACKEND_IMAGE}" 2>/dev/null | head -n1)"
printf '%s' "$backend_id" > backend-id
'''
    path.write_bytes(source)
    with pytest.raises(ValueError, match="revision"):
        helper.remote_build(source)
    monkeypatch.setattr(helper, "BUILD_SHA256", hashlib.sha256(source).hexdigest())
    monkeypatch.setenv("INFRATHON_SERVING_ROOT", str(root))
    monkeypatch.delenv("INFRATHON_PULL", raising=False)
    monkeypatch.setattr(sys, "argv", ["serving_build.py"])
    real = subprocess.run
    seen = []

    def run(args, **kwargs):
        seen.append(args[0])
        if args[0] == "docker":
            assert args[1] == "info"
            return
        return real(args, **kwargs)

    monkeypatch.setattr(helper.subprocess, "run", run)
    helper.main()
    assert seen == ["bash"] and not (root / "backend-id").exists()
    monkeypatch.setattr(sys, "argv", ["serving_build.py", "--build"])
    helper.main()
    assert path.read_bytes() == source and (root / "backend-id").read_text() == "null"
    (root / "fail").touch()
    with pytest.raises(SystemExit) as error:
        helper.main()
    assert error.value.code == 1 and path.read_bytes() == source


@pytest.fixture
def serving(monkeypatch):
    monkeypatch.syspath_prepend(str(TASK / "tests"))
    module(monkeypatch, "serving_check")
    module(monkeypatch, "input_volumes")
    module(monkeypatch, "host_runner")
    return module(monkeypatch, "host_adapter")


def test_cpu_services_do_not_use_default_nvidia_runtime():
    for directory in ("environment", "tests"):
        compose = yaml.safe_load((TASK / directory / "docker-compose.yaml").read_text())
        assert all(s["runtime"] == "runc" for s in compose["services"].values())
        assert "/var/run/docker.sock" not in json.dumps(compose)


def test_only_dedicated_local_host(serving):
    # The host guard must run before accessing any companion source.
    base = {"INFRATHON_DEDICATED_DOCKER": "1"}
    serving.require_dedicated(base)
    for wrong in ({}, dict(base, DOCKER_HOST="tcp://example.invalid"), dict(base, DOCKER_CONTEXT="other")):
        with pytest.raises(ValueError):
            serving.require_dedicated(wrong)


def test_launch_and_measurement_locks(serving, tmp_path):
    tmp_path.chmod(0o700)
    name = serving.MEASUREMENT_LOCK
    with serving.acquire(tmp_path, name):
        assert (tmp_path / name).stat().st_mode & 0o777 == 0o600
        with pytest.raises(BlockingIOError):
            serving.acquire(tmp_path, name)
    with serving.acquire(tmp_path, name):
        pass
    (tmp_path / "link").symlink_to(tmp_path / name)
    with pytest.raises(OSError):
        serving.acquire(tmp_path, "link")
    (tmp_path / name).chmod(0o644)
    with pytest.raises(ValueError):
        serving.acquire(tmp_path, name)
    tmp_path.chmod(0o755)
    with pytest.raises(ValueError):
        serving.acquire(tmp_path, "new")


def test_immutable_direct_inputs(serving, tmp_path, monkeypatch):
    import os
    contract = SimpleNamespace(PUBLIC_BASELINE_ENV="TEST_PUBLIC_DIRECT", HIDDEN_BASELINE_ENV="TEST_HIDDEN_DIRECT",
                               _configured_file=lambda name: Path(os.environ[name]))
    keys = (contract.PUBLIC_BASELINE_ENV, contract.HIDDEN_BASELINE_ENV)
    for key in keys:
        source = tmp_path / key
        source.write_text(key)
        monkeypatch.setenv(key, str(source))
    dest = tmp_path / "trial"
    dest.mkdir()
    serving.freeze_baselines(contract, dest)
    for key in keys:
        (tmp_path / key).write_text("changed")
        snapshot = Path(os.environ[key])
        assert snapshot.parent == dest and snapshot.read_text() == key
        assert snapshot.stat().st_mode & 0o777 == 0o400


def records(s):
    sid = "a" * 32
    sandbox_labels = {s.SANDBOX_LABEL: "true", s.SANDBOX_LABEL + ".owner": s.SANDBOX_OWNER,
                      s.SANDBOX_LABEL + ".id": sid}
    return {
        "container": {"Id": "b" * 64, "Config": {"Labels": {s.LABEL: s.OWNER, s.PROJECT_LABEL: s.PROJECT}}},
        "sandbox": {"Id": "c" * 64, "Config": {"Labels": sandbox_labels}, "Name": "/harbor-kv-swe-" + sid},
        "network": {"Id": "d" * 64, "Labels": {s.PROJECT_LABEL: s.PROJECT, s.NETWORK_LABEL: "backend-egress"},
                    "Name": s.PROJECT + "_backend-egress"},
    }


@pytest.mark.parametrize("kind", ["container", "sandbox", "network"])
def test_never_remove_mismatched_resources(serving, kind):
    entry = records(serving)[kind]
    identifier = entry["Id"]
    assert serving.owned(kind, identifier, entry)
    assert not serving.owned(kind, "0" * 64, entry)
    if kind in ("sandbox", "network"):
        assert not serving.owned(kind, identifier, dict(entry, Name="mismatch"))
    labels = entry.get("Config", entry)["Labels"]
    if kind == "network":
        labels[serving.LABEL] = "someone-else"
        assert not serving.owned(kind, identifier, entry)
        labels[serving.LABEL] = serving.OWNER
        labels[serving.NETWORK_LABEL] = "front"
        entry["Name"] = serving.PROJECT + "_front"
        assert serving.owned(kind, identifier, entry)
    for key in labels:
        old, labels[key] = labels[key], "invalid"
        assert not serving.owned(kind, identifier, entry)
        labels[key] = old


def test_inspect_and_cleanup_are_scoped_and_ordered(serving, monkeypatch):
    items = records(serving)
    pending, removed = dict(items), []

    def docker(*args, check=True):
        if args[0] == "ps" or args[:2] == ("network", "ls"):
            kind = "network" if args[0] == "network" else "container"
            if args[-1] == "label=" + serving.SANDBOX_LABEL + ".owner=" + serving.SANDBOX_OWNER:
                kind = "sandbox"
            else:
                assert args[-1] == "label=" + serving.PROJECT_LABEL + "=" + serving.PROJECT
            data = pending.get(kind, {}).get("Id", "")
        else:
            kind, = [k for k, v in pending.items() if v["Id"] == args[-1]]
            assert args[0] == ("network" if kind == "network" else "container")
            if args[1] == "inspect":
                data = json.dumps([pending[kind]])
            else:
                assert args[1] == "rm"
                removed.append(kind)
                del pending[kind]
                data = ""
        return subprocess.CompletedProcess(args, 0, stdout=data.encode())

    monkeypatch.setattr(serving, "docker", docker)
    pending = {"sandbox": items["sandbox"]}
    with pytest.raises(serving.CleanupError):
        serving.ensure_clean()
    assert not removed
    pending = dict(items)
    serving.reconcile()
    assert removed == ["container", "sandbox", "network"] and not pending


def test_reject_tampered_source_before_import(monkeypatch, tmp_path):
    check = module(monkeypatch, "serving_check")
    monkeypatch.setattr(check, "HERE", tmp_path)
    (tmp_path / "runtime/frozen").mkdir(parents=True)
    helper = tmp_path / "scripts/preflight.py"
    helper.parent.mkdir()
    helper.write_text("raise AssertionError('must not execute')")
    (tmp_path / "serving_files.json").write_text(json.dumps({"scripts/preflight.py": "0" * 64}))
    with pytest.raises(ValueError, match="revision"):
        check.runtime_sources(tmp_path)
    (tmp_path / "runtime/frozen/bad.pyc").touch()
    with pytest.raises(ValueError, match="Unexpected"):
        check.runtime_sources(tmp_path)


def test_image_inspect_detects_empty_docker_output(monkeypatch):
    check = module(monkeypatch, "serving_check")
    response = subprocess.CompletedProcess([], 1, stdout="\n", stderr="No such image")
    monkeypatch.setattr(check.subprocess, "run", lambda *args, **kw: response)
    with pytest.raises(ValueError, match="0/192"):
        check.inspect_images(["fixture"] * 192)


@pytest.mark.parametrize("identity,repo,ok", [("config", "manifest", True), ("manifest", "manifest", True),
                                               ("config", "wrong", False), ("wrong", "manifest", False)])
def test_image_digests(monkeypatch, tmp_path, identity, repo, ok):
    check = module(monkeypatch, "serving_check")
    p = tmp_path / "manifest.json"
    entry = dict(image_name="img", image_digest="config", official_manifest_digest="manifest", instance_id="abc")
    p.write_text(json.dumps({"instances": [entry]}))
    operator = SimpleNamespace(REQUIRED_DYNAMIC_IMAGES=["nested"], sha256_file=lambda p: hashlib.sha256(p.read_bytes()).hexdigest())
    stage = SimpleNamespace(EXPECTED_MANIFEST_SHA256=operator.sha256_file(p))
    calls = []

    def inspect(names):
        calls.append(names)
        return [(identity, ["img@" + repo])]

    monkeypatch.setattr(check, "inspect_images", inspect)
    if ok:
        check.check_images(operator, stage, p)
        assert calls == [["img"], ["nested"]]
    else:
        with pytest.raises(ValueError, match="digest"):
            check.check_images(operator, stage, p)
    p.write_text("{}")
    with pytest.raises(ValueError, match="manifest"):
        check.check_images(operator, stage, p)
