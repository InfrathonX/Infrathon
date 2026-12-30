"""Regression checks for the host-only Miles interruption fallback."""
import importlib.util
import subprocess
import sys
from unittest.mock import patch

import pytest
import yaml

from _harbor_support import EXTRAS, TASKS as EXPORT

TASKS = sorted(EXPORT.glob("miles-*"))
OWNER = "org.infrathon.miles.owner"
BIND = "org.infrathon.miles.trial"


@pytest.fixture()
def runner(monkeypatch):
    script = TASKS[0] / "tests/miles_runner.py"
    monkeypatch.setattr(sys, "path", sys.path.copy())
    spec = importlib.util.spec_from_file_location("miles_interrupt_test", script)
    module = importlib.util.module_from_spec(spec)
    # Other tasks ship different sforge modules. Import the packaged
    # version in isolation, then put the calling process back as found.
    with patch.dict(sys.modules):
        for name in list(sys.modules):
            if name.split(".")[0] in {"miles_common", "sforge"}:
                del sys.modules[name]
        spec.loader.exec_module(module)
        yield module


def test_topology_matrix_remains_authoritative(runner, monkeypatch):
    def probe(cmd, **kwargs):
        assert cmd == ["nvidia-smi", "topo", "-m"] and kwargs["timeout"] == 15
        return "GPU0 X SYS NV12\nGPU1 SYS X SYS\nGPU2 NV12 SYS X\n"

    monkeypatch.setattr(subprocess, "check_output", probe)
    assert runner.gpu_profile._nvlink_peers(0, 2)
    assert not runner.gpu_profile._nvlink_peers(0, 1)


@pytest.mark.parametrize("fault", [None, "other-peer", "inactive", "missing", "wrong-card", "same-bus",
                                    "one-way", "duplicate", "mismatched-speed-index"])
def test_fallback_needs_a_verified_bidirectional_link(runner, monkeypatch, fault):
    def probe(cmd, **kwargs):
        assert cmd[0] == "nvidia-smi" and kwargs["timeout"] > 0
        if cmd[1] == "topo":
            raise subprocess.CalledProcessError(255, cmd)
        idx = int(cmd[cmd.index("-i") + 1])
        assert idx in (4, 5)
        if cmd[1] == "-i":
            bus = "81" if idx == 4 or fault == "same-bus" else "A1"
            return f"{idx}, 00000000:{bus}:00.0\n"
        header = f"GPU {idx if fault != 'wrong-card' else 7}: NVIDIA\n"
        if cmd[-1] == "-s":
            if fault == "missing":
                return header
            if fault == "inactive" or (fault == "one-way" and idx == 5):
                return header + "Link 0: <inactive>\n"
            number = 1 if fault == "mismatched-speed-index" else 0
            return header + f" Link {number}: 26.562 GB/s\n"
        assert cmd[-1] == "-p"
        remote = "01" if fault == "other-peer" else ("a1" if idx == 4 else "81")
        return header + f" Link 0: 00000000:{remote}:00.0\n" * (2 if fault == "duplicate" else 1)

    monkeypatch.setattr(subprocess, "check_output", probe)
    if fault is None:
        assert runner.gpu_profile._nvlink_peers(4, 5)
    else:
        with pytest.raises(RuntimeError):
            runner.gpu_profile._nvlink_peers(4, 5)


@pytest.mark.parametrize("task", TASKS, ids=lambda task: task.name)
def test_only_job_resources_are_tagged(task):
    assert (task / "tests/host/miles_common/direct_nvlink.py").read_bytes() == (
        EXTRAS / "direct_nvlink.py").read_bytes()
    for scope in ("environment", "tests"):
        config = yaml.safe_load((task / scope / "docker-compose.yaml").read_text())
        assert config["networks"].get("default")
        for name, svc in config["services"].items():
            assert svc["labels"][OWNER] == "${INFRATHON_MILES_TRIAL:-setup-required}"
            assert (BIND in svc["labels"]) == (name in ("main", "judge"))
        for group in ("volumes", "networks"):
            for value in config.get(group, {}).values():
                if value.get("external"):
                    assert OWNER not in value.get("labels", {})
                else:
                    assert value["labels"][OWNER] == "${INFRATHON_MILES_TRIAL:-setup-required}"


@pytest.mark.parametrize("selector", ["", "setup-required", "a" * 33, "*"])
def test_invalid_cleanup_label_never_calls_docker(runner, selector, monkeypatch):
    monkeypatch.setattr(subprocess, "check_output", lambda *_a, **_kw: pytest.fail("Unsafe selector"))
    with pytest.raises(ValueError):
        runner.cleanup_interrupted(selector)


def test_normal_exit_leaves_lifetime_to_harbor(runner, monkeypatch):
    class Exited:
        def poll(self):
            return 0
    monkeypatch.setattr(runner, "cleanup_interrupted", lambda *_: pytest.fail("Unexpected cleanup"))
    runner.finish(Exited(), Exited(), "a" * 32, False)


def test_event_stream_eof_ends_child_and_cleans_the_same_trial(runner, monkeypatch):
    """Exercise a broken Docker event pipe without touching a running daemon."""
    original = subprocess.Popen
    spawned, cleaned = [], []

    def spawn(args, **kwargs):
        assert kwargs["start_new_session"] is True
        if args[:2] == ["docker", "events"]:
            spawned.append((args, original([sys.executable, "-I", "-S", "-c", "pass"], **kwargs)))
        else:
            assert args == ["harbor", "run"]
            trial = kwargs["env"]["INFRATHON_MILES_TRIAL"]
            assert f"label={BIND}={trial}" in spawned[0][0]
            child = original([sys.executable, "-I", "-S", "-c", "import time; time.sleep(8)"],
                             stderr=subprocess.DEVNULL, **kwargs)
            spawned.append((trial, child))
        return spawned[-1][1]

    def cleanup(trial):
        assert spawned[1][1].poll() not in (None, 0)
        cleaned.append(trial)

    monkeypatch.setattr(subprocess, "Popen", spawn)
    monkeypatch.setattr(runner, "cleanup_interrupted", cleanup)
    with pytest.raises(RuntimeError, match="Lost Docker event stream"):
        runner.run(["harbor", "run"], {})
    assert cleaned == [spawned[1][0]]
    assert all(child.poll() is not None for _, child in spawned)


def test_brief_daemon_outage_requires_another_cleanup_scan(runner, monkeypatch):
    trial, cid = "1" * 32, "a" * 64
    scans, removed = [], []

    def docker(argv, **kwargs):
        if argv[2] == "ls":
            assert f"label={OWNER}={trial}" in argv
            scans.append(argv[1])
            if len(scans) == 1:
                raise subprocess.CalledProcessError(1, argv)
            if argv[1] == "container" and not removed:
                return cid + "\n"
            return ""
        assert argv == ["docker", "container", "rm", "--force", cid]
        removed.append(cid)
        return ""

    monkeypatch.setattr(subprocess, "check_output", docker)
    monkeypatch.setattr(runner.time, "sleep", lambda _: None)
    runner.cleanup_interrupted(trial)
    assert removed == [cid]
    assert scans[:2] == ["container", "container"]
    assert scans[2:] == ["container", "network", "volume"] * 2


def test_incomplete_cleanup_fails_closed(runner, monkeypatch):
    # Serve a volume with a stale name, owned by another invocation.
    def docker(argv, **kwargs):
        assert "rm" not in argv
        if argv[1:3] == ["volume", "ls"]:
            return "stale-volume\n"
        if argv[1:3] == ["volume", "inspect"]:
            return "b" * 32 + "\n"
        assert "label=" + OWNER + "=" + "a" * 32 in argv
        return ""
    monkeypatch.setattr(subprocess, "check_output", docker)
    monkeypatch.setattr(runner.time, "sleep", lambda _: None)
    with pytest.raises(RuntimeError, match="cleanup incomplete"):
        runner.cleanup_interrupted("a" * 32, timeout=0.02)


@pytest.mark.parametrize(("tag", "expected"), [
    ("same demo__verifier__trial default", True),
    ("same demo__env default", False),
    ("same demo__verifier__trial other", False),
    ("different demo__verifier__trial default", False),
])
def test_sidecar_lookup_needs_an_owned_verifier_network(runner, tag, expected, monkeypatch):
    trial, network, sidecar = "3" * 32, "1" * 64, "2" * 64
    removed = []
    net = "network=" + network

    def docker(argv, **kwargs):
        if "ls" in argv and net in argv:
            assert expected
            assert "label=com.docker.compose.project=demo__verifier__trial" in argv
            assert "label=com.docker.compose.service=harbor-docker-egress-control-sidecar" in argv
            return sidecar + "\n"
        if "ls" in argv:
            assert "label=" + OWNER + "=" + trial in argv
            return network + "\n" if argv[1] == "network" and network not in removed else ""
        if argv[1:3] == ["network", "inspect"]:
            assert argv[-1] == network
            return tag.replace("same", trial) + "\n"
        assert argv[2] == "rm"
        removed.append(argv[-1])
        return ""

    monkeypatch.setattr(subprocess, "check_output", docker)
    monkeypatch.setattr(runner.time, "sleep", lambda _: None)
    runner.cleanup_interrupted(trial)
    assert removed == ([sidecar, network] if expected else [network])
