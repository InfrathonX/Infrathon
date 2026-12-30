"""Exercise the downloaded wizard without calling a model or launching a trial."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shlex
import shutil
import stat
import subprocess
import sys
from types import SimpleNamespace

import pytest
import yaml

from _harbor_support import LMCACHE, TASKS

dotenv_values = pytest.importorskip("dotenv").dotenv_values
JobConfig = pytest.importorskip("harbor.models.job.config").JobConfig
Packager = pytest.importorskip("harbor.publisher.packager").Packager

TASK = TASKS / LMCACHE


FIRST = ("", "", "DATA")  # Work GPU, Judge GPU, then the dataset copy the missing input comes from
AGAIN = ("", "")          # the verified input is reused


@pytest.fixture
def demo(tmp_path, monkeypatch):
    task = tmp_path / TASK.name
    shutil.copytree(TASK, task)
    # A dataset copy with a small stand-in for the Judge's cases.
    data = tmp_path / "dataset"
    sample = data / TASK.name / "judge/final_cases.json"
    sample.parent.mkdir(parents=True)
    sample.write_bytes(b"test-only-asset")
    manifest = json.loads((task / "tests/assets_manifest.json").read_text())
    manifest["assets"][0].update(size=sample.stat().st_size, sha256=hashlib.sha256(sample.read_bytes()).hexdigest())
    (task / "tests/assets_manifest.json").write_text(json.dumps(manifest))
    monkeypatch.chdir(task)
    monkeypatch.setattr(sys, "argv", ["tests/setup_run.py"])
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("INFRATHON_ASSETS_SOURCE", "")  # restored after the wizard sets it
    for key in list(os.environ):
        if key.startswith(("INFRATHON_", "OPENAI_", "CODEX_", "ANTHROPIC_", "SFORGE_", "CLAUDE_", "HF_")):
            monkeypatch.delenv(key)
    # The wizard's own modules come from this copy, not from an earlier test's.
    for key in ("port_setup", "prepare_assets", "upstream_assets"):
        monkeypatch.setitem(sys.modules, key, None)
        del sys.modules[key]
    monkeypatch.syspath_prepend(str(task / "tests"))
    spec = importlib.util.spec_from_file_location("setup_run", task / "tests/setup_run.py")
    setup = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(setup)

    work = tmp_path / "work user.json"
    reviewer = tmp_path / "review #1.json"
    work.write_text(json.dumps({"tokens": {"access_token": "worker-fixture"}}))
    reviewer.write_text(json.dumps({"tokens": {"access_token": "reviewer-fixture"}}))
    commands = []
    monkeypatch.setattr(setup, "shutil", SimpleNamespace(
        which=lambda _: "/bin/harbor", rmtree=shutil.rmtree, copyfile=shutil.copyfile))
    def run(command, **_):
        if command[0] != "docker":  # the wizard first asks whether Docker works
            commands.append(command)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(setup, "subprocess", SimpleNamespace(
        CalledProcessError=subprocess.CalledProcessError, TimeoutExpired=subprocess.TimeoutExpired, run=run))
    monkeypatch.setattr(setup.port_setup, "host_gpus", list)

    def answer(*values, secrets=()):
        answers = iter(str(data) if x == "DATA" else str(x) for x in values)
        hidden = iter(secrets)
        monkeypatch.setattr("builtins.input", lambda _: next(answers))
        monkeypatch.setattr(setup.getpass, "getpass", lambda _: next(hidden))
        setup.main()
        assert list(answers) == list(hidden) == []
        assert all(cmd[1] == "lint" or cmd[-1] == "--dry-run" for cmd in commands)
        if "-c" in commands[-1]:
            return Path(commands[-1][3]).parent
        if "--env-file" in commands[-1]:
            return Path(commands[-1][commands[-1].index("--env-file") + 1])

    return SimpleNamespace(task=task, setup=setup, sample=sample, work=work, reviewer=reviewer,
                           commands=commands, run=answer, private=tmp_path / ".infrathon")


def test_check_only_requires_nothing(demo):
    demo.run("")
    assert [cmd[1] for cmd in demo.commands] == ["lint", "run"]
    assert not demo.private.exists()
    assert not demo.setup.prepare_assets.asset_root().exists()


def test_unavailable_docker_and_unknown_gpus_stop_before_any_question(demo, monkeypatch):
    monkeypatch.setattr(demo.setup.port_setup, "host_gpus", lambda: ["0", "1"])
    with pytest.raises(ValueError, match="lists no GPU 7 on this host, only 0, 1"):
        demo.run("1", "7")
    monkeypatch.setattr(demo.setup.subprocess, "run", lambda command, **_: SimpleNamespace(
        returncode=int(command == ["docker", "info"])))
    for option in "0123":
        with pytest.raises(ValueError, match="`docker info` failed. Every option needs Docker"):
            demo.run(option)
    assert not demo.commands and not demo.private.exists()


def test_oracle_private_copy_for_restrictive_tar_extraction(demo, capsys):
    root = demo.task / "solution"
    (demo.task / ".env.local").write_text("PRIVATE=must-stay-on-host\n")
    for p in root.iterdir():
        p.chmod(0o700 if p.name == "solve.sh" else 0o600)
    before = Packager.compute_content_hash(demo.task)[0]
    demo.run("0")
    assert "permissions are restricted" in capsys.readouterr().out
    demo.run("1", *FIRST)
    staged = Path(demo.commands[-1][3])
    assert staged.is_absolute() and not staged.is_relative_to(demo.task)
    assert not (staged.parent.stat().st_mode & 0o077)
    assert not (staged / ".env.local").exists()
    assert not ((root / "solve.sh").stat().st_mode & 0o077)
    assert (staged / "solution/solve.sh").stat().st_mode & 0o005 == 0o005
    assert all(p.stat().st_mode & 0o004 for p in (staged / "solution").iterdir())
    assert Packager.compute_content_hash(staged)[0] == before


def test_oracle_rejects_external_reference_link(demo):
    (demo.task / "solution/foo").symlink_to(demo.work)
    with pytest.raises(ValueError, match="ordinary files"):
        demo.setup.oracle_task()


def test_oracle_and_rerun_leave_package_intact(demo, capsys):
    digest = Packager.compute_content_hash(demo.task)[0]
    original = demo.task / ".env.local"
    original.write_text("SFORGE_LLM_JUDGE_MODE=enforce\n")
    first = demo.run("1", "7", "", "DATA")
    printed = shlex.split(capsys.readouterr().out.splitlines()[-1])
    assert printed == ["harbor", "run", "-p", ".", "-a", "oracle", "--env-file", str(first)]
    env = dotenv_values(first)
    assert env["SFORGE_LLM_JUDGE_MODE"] == "off"
    assert env["INFRATHON_WORK_GPU"] == env["INFRATHON_JUDGE_GPU"] == "7"
    assert first.is_relative_to(demo.private / "lmcache-kv-transfer")
    assert [p.name for p in first.parent.iterdir()] == ["oracle.env"]
    assert stat.S_IMODE(first.stat().st_mode) == 0o600 and stat.S_IMODE(first.parent.stat().st_mode) == 0o700
    before = first.read_bytes()
    second = demo.run("1", *AGAIN)
    assert second != first and first.read_bytes() == before
    assert dotenv_values(second)["INFRATHON_WORK_GPU"] == "0"
    assert original.read_text() == "SFORGE_LLM_JUDGE_MODE=enforce\n"
    assert Packager.compute_content_hash(demo.task)[0] == digest


def test_work_and_judge_can_use_separate_gpus(demo):
    env = dotenv_values(demo.run("1", "2", "5", "DATA"))
    assert (env["INFRATHON_WORK_GPU"], env["INFRATHON_JUDGE_GPU"]) == ("2", "5")


@pytest.mark.parametrize("profile,agent,key", [
    ("2", "codex", "OPENAI_API_KEY"), ("3", "claude-code", "ANTHROPIC_API_KEY"),
])
def test_reviewed_runs_need_no_manual_job_edits(demo, monkeypatch, capsys, profile, agent, key):
    monkeypatch.setenv(key, "worker-api-fixture")
    extra = [demo.work] if profile == "2" else ["", "env"]
    digest = Packager.compute_content_hash(demo.task)[0]
    folder = demo.run(profile, *FIRST, *extra, "worker-model", "", "", demo.reviewer, "review-model", "")
    path = folder / "job.yaml"
    spec = JobConfig.model_validate(yaml.safe_load(path.read_text()))
    assert len(spec.agents) == 1 and spec.agents[0].name == agent
    assert spec.agents[0].model_name.split("/")[-1] == "worker-model"
    assert spec.agents[0].kwargs["config"]["hooks"]["Stop"]
    assert (demo.task / spec.tasks[0].path).resolve() == demo.task
    assert (demo.task / spec.environment.extra_docker_compose[0]).is_file()
    settings = dotenv_values(folder / "run.env")
    assert settings["CODEX_AUTH_JSON_PATH"] == (str(demo.work) if profile == "2" else "")
    assert settings["SFORGE_LLM_JUDGE_CODEX_AUTH_JSON"] == str(demo.reviewer)
    assert settings["SFORGE_LLM_JUDGE_MODE"] == "enforce"
    assert settings["SFORGE_LLM_JUDGE_ON_ERROR"] == "block"
    assert settings["SFORGE_LLM_JUDGE_MODEL"] == "review-model"
    assert settings["SFORGE_LLM_JUDGE_API_BASE_URL"] == ""
    assert not settings["SFORGE_LLM_JUDGE_API_KEY_FILE"]
    assert settings["SFORGE_LLM_JUDGE_REASONING_EFFORT"] == "xhigh"
    assert settings["OPENAI_BASE_URL"] == settings["OPENAI_API_BASE"] == ""
    assert not folder.is_relative_to(demo.task)
    assert stat.S_IMODE(folder.stat().st_mode) == 0o700
    for file in folder.iterdir():
        assert stat.S_IMODE(file.stat().st_mode) == 0o600
        assert "fixture" not in file.read_text()
    assert "fixture" not in capsys.readouterr().out
    assert Packager.compute_content_hash(demo.task)[0] == digest


def test_two_api_keys_stay_out_of_generated_files(demo, monkeypatch, capsys):
    monkeypatch.setenv("OPENAI_API_KEY", "agent-side-test-key")
    key = demo.task.parent / "reviewer.key"
    key.write_text("audit-side-test-key\n")
    folder = demo.run("2", *FIRST, "api", "", "env", "", "", "1", "api", "", key, "", "")
    env = dotenv_values(folder / "run.env")
    assert env["SFORGE_LLM_JUDGE_API_KEY_FILE"] == str(key)
    assert not env["SFORGE_LLM_JUDGE_CODEX_AUTH_JSON"] and not env["CODEX_AUTH_JSON_PATH"]
    assert env["SFORGE_LLM_JUDGE_API_BASE_URL"] == "https://api.openai.com/v1"
    assert "test-key" not in capsys.readouterr().out
    assert all("test-key" not in f.read_text() for f in folder.iterdir())


def test_shared_or_invalid_credentials_rejected_before_dry_run(demo, monkeypatch):
    demo.reviewer.write_text(json.dumps({"tokens": {"access_token": "worker-fixture"}, "other": 1}))
    with pytest.raises(ValueError, match="separate credentials"):
        demo.run("2", *FIRST, demo.work, "", "", "", demo.reviewer, "", "")
    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        demo.run("3", *AGAIN, "", "env")
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        demo.run("2", *AGAIN, "api", "", "env")
    monkeypatch.setenv("OPENAI_API_KEY", "fixture")
    key = demo.task.parent / "reviewer.key"
    key.write_text("fixture")
    with pytest.raises(ValueError, match="separate credentials"):
        demo.run("2", *AGAIN, "api", "", "env", "", "", "1", "api", "", key, "", "")
    with pytest.raises(ValueError, match="outside the task directory"):
        demo.run("2", *AGAIN, "tests/configs/llm-judge.yaml")
    assert not demo.commands and not demo.private.exists()


def test_damaged_or_missing_input_and_invalid_gpu_are_rejected(demo, tmp_path):
    AssetError = demo.setup.prepare_assets.assets.AssetError
    demo.sample.write_bytes(b"damaged")
    with pytest.raises(AssetError, match="does not match the manifest"):
        demo.run("1", *FIRST)
    with pytest.raises(ValueError, match="copy of the dataset"):
        demo.run("1", "", "", tmp_path / "elsewhere")
    with pytest.raises(ValueError, match="--list"):
        demo.run("1", "", "", "")
    with pytest.raises(ValueError, match="GPU"):
        demo.run("1", "0,1")
    assert not demo.commands and not demo.private.exists()


def test_failed_download_says_how_to_get_access(demo, monkeypatch):
    def refuse(**_):
        raise PermissionError("restricted")

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(
        hf_hub_download=refuse, snapshot_download=refuse))
    with pytest.raises(demo.setup.prepare_assets.assets.AssetError) as error:
        demo.run("1", "", "", "hf")
    message = demo.setup.explain(error.value)
    assert "judge/final_cases.json" in message and "hf auth login" in message
    # Unexpected errors can quote private paths or responses. Only their type is shown.
    assert demo.setup.explain(OSError("private-diagnostic")) == "OSError"
    failed = subprocess.CalledProcessError(1, [sys.executable, str(demo.task / "tests/prepare_extra.py"), "/private"])
    assert "prepare_extra.py failed" in demo.setup.explain(failed)
    assert "/private" not in demo.setup.explain(failed)


WORK_KEY = "synthetic-work-credential+Ab.1=="
REVIEW_KEY = "synthetic-review-credential:7_#"


def gateway_run(demo, worker, reviewer, *, header="bearer", first=True):
    w = (["api", "https://work.invalid/v1"] if worker == "codex" else
         ["https://work.invalid/apps/anthropic", header])
    r = (["api", "https://review.invalid/proxy/v1/"] if reviewer == "codex" else
         ["https://review.invalid/apps/anthropic/", header])
    return demo.run("2" if worker == "codex" else "3", "4", *(["", "DATA"] if first else [""]),
                    *w, "", "org/work-1:trial", "medium", reviewer,
                    *r, "", "other/judge-1", "high", secrets=(WORK_KEY, REVIEW_KEY))


@pytest.mark.parametrize("worker", ["codex", "claude-code"])
@pytest.mark.parametrize("reviewer", ["codex", "claude-code"])
def test_independent_routes_and_private_keys(demo, worker, reviewer, monkeypatch, capsys):
    digest = Packager.compute_content_hash(demo.task)[0]
    monkeypatch.setenv("CODEX_AUTH_JSON_PATH", str(demo.work))
    monkeypatch.setenv("SFORGE_LLM_JUDGE_CODEX_AUTH_JSON", str(demo.reviewer))
    folder = gateway_run(demo, worker, reviewer)
    raw = (folder / "job.yaml").read_text()
    job = JobConfig.model_validate(yaml.safe_load(raw))
    agent, = job.agents
    assert agent.name == worker
    assert agent.base_url == ("https://work.invalid/v1" if worker == "codex" else
                              "https://work.invalid/apps/anthropic")
    assert agent.model_name == ("openai/" if worker == "codex" else "anthropic/") + "org/work-1:trial"
    assert agent.kwargs["reasoning_effort"] == "medium" and agent.kwargs["config"]["hooks"]["Stop"]
    assert agent.model_api_key_name == ("OPENAI_API_KEY" if worker == "codex" else "ANTHROPIC_AUTH_TOKEN")
    assert "review.invalid" not in raw and "other/judge-1" not in raw
    values = dotenv_values(folder / "run.env")
    assert values[agent.model_api_key_name] == WORK_KEY
    assert values["INFRATHON_WORK_GPU"] == values["INFRATHON_JUDGE_GPU"] == "4"
    assert values["SFORGE_LLM_JUDGE_AGENT"] == reviewer
    assert values["SFORGE_LLM_JUDGE_MODEL"] == "other/judge-1"
    assert values["SFORGE_LLM_JUDGE_REASONING_EFFORT"] == "high"
    assert values["SFORGE_LLM_JUDGE_MODE"] == "enforce" and values["SFORGE_LLM_JUDGE_ON_ERROR"] == "block"
    assert values["SFORGE_LLM_JUDGE_ENGINE"] == "agent"
    assert values["SFORGE_LLM_JUDGE_API_BASE_URL"] == ("https://review.invalid/proxy/v1" if reviewer == "codex"
                                                      else "https://review.invalid/apps/anthropic")
    assert values["INFRATHON_REVIEW_CLAUDE_HEADER"] == ("bearer" if reviewer == "claude-code" else "")
    assert values["SFORGE_LLM_JUDGE_CODEX_AUTH_JSON"] == values["CODEX_AUTH_JSON_PATH"] == ""
    assert values["INFRATHON_REVIEW_API_KEY"] == ""
    secret = Path(values["SFORGE_LLM_JUDGE_API_KEY_FILE"])
    assert secret.parent == folder and secret.read_text().strip() == REVIEW_KEY
    assert REVIEW_KEY not in (folder / "run.env").read_text()
    assert folder.is_relative_to(demo.private) and not folder.is_relative_to(demo.task)
    assert stat.S_IMODE(folder.stat().st_mode) == 0o700
    assert all(stat.S_IMODE(f.stat().st_mode) == 0o600 for f in folder.iterdir())
    out = capsys.readouterr().out
    assert shlex.split(out.splitlines()[-1]) == demo.commands[-1][:-1]
    assert "work.invalid" in out and "review.invalid" in out
    for key in WORK_KEY, REVIEW_KEY:
        assert key not in raw + out + str(demo.commands)
    assert Packager.compute_content_hash(demo.task)[0] == digest


def test_login_and_custom_reviewer_remain_separate_across_reruns(demo, monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "https://stale.invalid/v1")
    monkeypatch.setenv("OPENAI_API_BASE", "https://stale.invalid/")
    folder = demo.run("2", *FIRST, demo.work, "", "", "2", "https://review.invalid",
                      "x-api-key", "", "model", "", secrets=(REVIEW_KEY,))
    first = {f.name: f.read_bytes() for f in folder.iterdir()}
    env = dotenv_values(folder / "run.env")
    job = JobConfig.model_validate(yaml.safe_load(first["job.yaml"]))
    assert job.agents[0].base_url is None and job.agents[0].model_api_key_name is None
    assert env["OPENAI_BASE_URL"] == env["OPENAI_API_BASE"] == ""
    assert env["CODEX_AUTH_JSON_PATH"] == str(demo.work)
    assert env["SFORGE_LLM_JUDGE_AGENT"] == "claude-code"
    assert env["SFORGE_LLM_JUDGE_REASONING_EFFORT"] == "auto"
    assert env["INFRATHON_REVIEW_CLAUDE_HEADER"] == "x-api-key"
    second = gateway_run(demo, "codex", "codex", first=False)
    assert folder != second and {f.name: f.read_bytes() for f in folder.iterdir()} == first


def test_custom_work_key_file_and_codex_login_reviewer(demo):
    key = demo.task.parent / "work.key"
    key.write_text(WORK_KEY + "\n")
    folder = demo.run("2", *FIRST, "api", "https://a.invalid/compatible-mode/v1", key,
                      "openai/work", "", "", demo.reviewer, "", "")
    env = dotenv_values(folder / "run.env")
    job = yaml.safe_load((folder / "job.yaml").read_text())
    assert env["OPENAI_API_KEY"] == WORK_KEY
    assert env["SFORGE_LLM_JUDGE_CODEX_AUTH_JSON"] == str(demo.reviewer)
    assert env["SFORGE_LLM_JUDGE_API_BASE_URL"] == ""
    assert job["agents"][0]["kwargs"]["reasoning_effort"] is None
    assert job["agents"][0]["model_name"] == "openai/openai/work"


@pytest.mark.parametrize("value", ["host", "file:///etc/passwd", "https://name:pwd@host/v1",
                                   "https://host/v1?token=private", "https://host/v1#frag",
                                   "https://h:bad/v1", "https://h:4443/v1", "https://h/v1/responses/",
                                   "https://h/v1/messages", "https://h/v1/chat/completions",
                                   "https://h/a\nb", "https://h/${ENV}"])
def test_reject_ambiguous_or_secret_bearing_reviewer_urls(demo, value):
    with pytest.raises(ValueError) as error:
        demo.setup.base_url(value, "codex", reviewer=True)
    assert "private" not in str(error.value) and "pwd" not in str(error.value)


def test_gateway_requires_model_valid_header_and_valid_effort(demo):
    with pytest.raises(ValueError, match="model ID"):
        demo.run("2", *FIRST, "api", "https://h/v1", "", "", secrets=(WORK_KEY,))
    with pytest.raises(ValueError, match="authentication"):
        demo.run("3", *AGAIN, "https://h", "invalid")
    with pytest.raises(ValueError, match="reasoning effort"):
        demo.run("3", *AGAIN, "", "", "", "bogus", secrets=(WORK_KEY,))
    with pytest.raises(ValueError, match="Remove the trailing"):
        demo.run("3", *AGAIN, "https://host/v1")
    with pytest.raises(ValueError, match="Reviewer"):
        demo.run("2", *AGAIN, demo.work, "", "", "bad")
    assert not demo.commands


@pytest.mark.parametrize("secret", ["", "foo\nbar", "hello world", '{"tokens":{}}', "OPENAI_API_KEY=abc",
                                    "ANTHROPIC_AUTH_TOKEN=abc", "hf_secret", "a${VALUE}b", 'a"b', "a\\b"])
def test_malformed_keys_are_not_written(demo, secret):
    with pytest.raises(ValueError, match="API key"):
        demo.run("2", *FIRST, "api", "", "", secrets=(secret,))
    assert not demo.commands and not demo.private.exists()


def test_failed_check_cleans_up_new_private_files_only(demo, monkeypatch):
    first = gateway_run(demo, "codex", "claude-code")
    monkeypatch.setattr(demo.setup.subprocess, "run", lambda command, **_: SimpleNamespace(
        returncode=2 * (command[0] == "harbor"), stdout="a table\n", stderr="Dry run failed: no such model\nmore\n"))
    with pytest.raises(ValueError, match="did not pass:\nDry run failed: no such model$"):
        gateway_run(demo, "claude-code", "codex", first=False)
    assert list(first.parent.iterdir()) == [first] and (first / "reviewer.key").exists()


def test_refuse_inputs_and_secrets_inside_task(demo, monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(demo.task))
    with pytest.raises(ValueError, match="assets directory outside the task"):
        gateway_run(demo, "codex", "codex")
    monkeypatch.setenv("INFRATHON_ASSETS_ROOT", str(tmp_path / "assets"))
    with pytest.raises(ValueError, match="outside the task directory"):
        gateway_run(demo, "codex", "codex")
    assert not (demo.task / ".infrathon").exists() and not (demo.task / ".cache").exists()


def test_docker_overlay_uses_only_the_chosen_reviewer_credentials(demo):
    if not shutil.which("docker"):
        pytest.skip("Docker not installed")
    env = dict(PATH=os.environ["PATH"], HOME=str(Path.home()))
    if subprocess.run(["docker", "compose", "version"], env=env, capture_output=True, timeout=10).returncode:
        pytest.skip("Compose not installed")
    folder = gateway_run(demo, "codex", "claude-code", header="x-api-key")
    base = Path.home() / "base.yaml"
    base.write_text("services:\n  main:\n    build: .\n")
    proc = subprocess.run(["docker", "compose", "--env-file", os.devnull,
                           "--project-directory", demo.task / "environment",
                           "-f", base, "-f", "environment/docker-compose.yaml", "-f", "tests/configs/llm-judge.yaml",
                           "config", "--format", "json"], check=True, text=True, timeout=20, capture_output=True,
                          env=env | dotenv_values(folder / "run.env"))
    cfg = json.loads(proc.stdout)
    services = cfg["services"]
    rr = services["reviewer"]
    for name in ("reviewer", "review-egress"):
        assert services[name]["build"]["args"]["REVIEW_AGENT"] == "claude-code"
    assert rr["environment"]["SFORGE_LLM_JUDGE_API_BASE_URL"] == "https://review.invalid/apps/anthropic"
    assert rr["environment"]["INFRATHON_REVIEW_CLAUDE_HEADER"] == "x-api-key"
    assert cfg["secrets"]["reviewer-api-key"]["file"] == str(folder / "reviewer.key")
    for name in ("main", "judge", "review-egress"):
        assert not services[name].get("secrets")
        assert "review.invalid" not in json.dumps(services[name])
    assert WORK_KEY not in proc.stdout and REVIEW_KEY not in proc.stdout


@pytest.mark.parametrize("worker,header", [
    ("codex", ""), ("claude-code", "x-api-key"), ("claude-code", "bearer"),
])
def test_harbor_selects_gateway_over_ambient_credentials(demo, monkeypatch, worker, header):
    from harbor.agents.installed.claude_code import ClaudeCode
    from harbor.agents.installed.codex import Codex

    # Model the two actual sources used by the CLI. --env-file wins over the
    # ambient environment, and the CLI command never receives a literal secret.
    key_name = ("OPENAI_API_KEY" if worker == "codex" else
                ("ANTHROPIC_API_KEY" if header == "x-api-key" else "ANTHROPIC_AUTH_TOKEN"))
    base_name = "OPENAI_BASE_URL" if worker == "codex" else "ANTHROPIC_BASE_URL"
    base = "https://work.invalid" + ("/v1" if worker == "codex" else "/anthropic")
    stale = {
        "CODEX_AUTH_JSON_PATH": str(demo.work), "CODEX_FORCE_AUTH_JSON": "true",
        "OPENAI_API_KEY": "stale-openai", "CODEX_API_KEY": "stale-codex",
        "OPENAI_API_BASE": "https://stale.invalid", "CLAUDE_CODE_EFFORT_LEVEL": "invalid-stale",
        "ANTHROPIC_API_KEY": "stale-anthropic", "ANTHROPIC_AUTH_TOKEN": "stale-bearer",
        "ANTHROPIC_DEFAULT_HAIKU_MODEL": "stale-model", "CLAUDE_CODE_OAUTH_TOKEN": "stale-oauth",
        "SFORGE_LLM_JUDGE_API_BASE_URL": "https://review.invalid/v1", base_name: base,
    }
    for name, value in stale.items():
        monkeypatch.setenv(name, value)
    prompt = ["2", *FIRST, "api", ""] if worker == "codex" else ["3", *FIRST, "", header]
    folder = demo.run(*prompt, "", "route/work-2026", "", "1", "api", "", "", "route/review", "",
                      secrets=(WORK_KEY, REVIEW_KEY))
    values = dotenv_values(folder / "run.env")
    assert values["SFORGE_LLM_JUDGE_API_BASE_URL"] == "https://review.invalid/v1"
    for name, value in values.items():
        monkeypatch.setenv(name, value)
    spec = JobConfig.model_validate(yaml.safe_load((folder / "job.yaml").read_text())).agents[0]
    cls = Codex if worker == "codex" else ClaudeCode
    agent = cls(logs_dir=folder, model_name=spec.model_name, base_url=spec.base_url,
                model_api_key_name=spec.model_api_key_name, **spec.kwargs)
    assert agent._resolved_model_name() == "route/work-2026"
    assert spec.kwargs["reasoning_effort"] is None
    assert "effort" not in agent.build_cli_flags()
    if worker == "codex":
        assert not agent._resolve_auth_json_path()
        assert agent._build_effective_config(agent._resolved_base_url())["openai_base_url"] == base
        auth = agent.model_connection.env
    else:
        auth = agent._resolve_auth_env()
        assert agent._model_alias_env("route/work-2026", all_aliases=True)["ANTHROPIC_DEFAULT_HAIKU_MODEL"] == "route/work-2026"
    assert auth[key_name] == WORK_KEY and auth[base_name] == base
    assert "stale" not in str(auth) and REVIEW_KEY not in str(auth)


def test_invalid_inherited_endpoint_is_not_printed_or_used(demo, monkeypatch, capsys):
    monkeypatch.setenv("OPENAI_BASE_URL", "https://host.invalid/v1?secret=redactme")
    with pytest.raises(ValueError, match="base URL"):
        demo.run("2", *FIRST, "api", "")
    assert "redactme" not in capsys.readouterr().out


def test_same_pasted_key_never_reaches_disk_or_terminal(demo, capsys):
    with pytest.raises(ValueError, match="separate credentials"):
        demo.run("2", *FIRST, "api", "", "", "", "", "2", "", "", "", "",
                 secrets=[WORK_KEY, WORK_KEY])
    assert WORK_KEY not in capsys.readouterr().out
    assert not demo.private.exists()
