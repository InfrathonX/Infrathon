"""Harbor job and reviewer isolation. Rendering Compose starts no containers."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from _harbor_support import LMCACHE, REVIEW, TASKS

JobConfig = pytest.importorskip("harbor.models.job.config").JobConfig
# The job files a download runs: tests/configs inside the task, from the task root.
TASK = TASKS / LMCACHE
JOB = TASK / "tests/configs/claude-code.yaml"


@pytest.mark.parametrize("agent", ["claude-code", "codex"])
def test_reviewer_settings_do_not_enter_work_or_verifier(agent):
    path = TASK / f"tests/configs/{agent}.yaml"
    job = JobConfig.model_validate(yaml.safe_load(path.read_text()))
    assert job.n_concurrent_trials == 1
    work = job.agents[0]
    assert work.name == agent and "Stop" in work.kwargs["config"]["hooks"]
    assert work.override_timeout_sec is None
    if agent == "codex":
        assert work.model_name == "openai/gpt-6.2-sol" and work.kwargs["reasoning_effort"] == "max"
        assert work.kwargs["dangerously_bypass_hook_trust"]
        assert not work.kwargs["config"]["agents"]["enabled"]
    assert not job.environment.env
    assert [task.path for task in job.tasks] == [Path(".")]
    assert job.environment.extra_docker_compose == [Path("tests/configs/llm-judge.yaml")]
    profile = yaml.safe_load((TASK / job.environment.extra_docker_compose[0]).read_text())
    services = profile["services"]
    assert set(services) == {"judge", "reviewer", "review-egress"}
    settings = services["reviewer"]["environment"]
    assert services["judge"]["environment"] == {"INFRATHON_REVIEW_MODE": settings["SFORGE_LLM_JUDGE_MODE"]}
    assert all("KEY" not in k and "AUTH" not in k for k in settings)
    for name in ("reviewer", "review-egress"):
        args = services[name]["build"]["args"]
        for key in ("AGENT", "MODE", "ENGINE"):
            assert args["REVIEW_" + key] == settings["SFORGE_LLM_JUDGE_" + key]


def test_compose_job_resolves_reviewer_only(tmp_path):
    # An empty HOME and --env-file keep the developer's credentials and
    # Compose defaults out of this test.
    env = {"PATH": os.environ["PATH"], "HOME": str(tmp_path)}
    if not shutil.which("docker") or subprocess.run(
        ["docker", "compose", "version"], capture_output=True, env=env, timeout=10
    ).returncode:
        pytest.skip("Docker Compose not installed")
    job = JobConfig.model_validate(yaml.safe_load(JOB.read_text()))
    task = TASK / job.tasks[0].path
    base = tmp_path / "work.yaml"
    base.write_text("services:\n  main:\n    build: .\n")
    env.update(INFRATHON_ASSETS_ROOT=str(tmp_path), INFRATHON_REVIEW_API_KEY="fixture-review-key",
               SFORGE_LLM_JUDGE_MODE="shadow", SFORGE_LLM_JUDGE_AGENT="claude-code",
               SFORGE_LLM_JUDGE_MODEL="fixture-model", SFORGE_LLM_JUDGE_ON_ERROR="block",
               SFORGE_LLM_JUDGE_API_BASE_URL="https://review.invalid/v1")
    result = subprocess.run(
        ["docker", "compose", "--env-file", os.devnull, "--project-directory", task / "environment",
         "-f", base, "-f", task / "environment/docker-compose.yaml",
         "-f", TASK / job.environment.extra_docker_compose[0], "config", "--format", "json"],
        env=env, check=True, capture_output=True, timeout=10,
    )
    services = json.loads(result.stdout)["services"]
    reviewer = services.pop("reviewer")
    assert reviewer["environment"]["INFRATHON_REVIEW_API_KEY"] == "fixture-review-key"
    assert reviewer["environment"]["SFORGE_LLM_JUDGE_MODEL"] == "fixture-model"
    assert reviewer["environment"]["SFORGE_LLM_JUDGE_ON_ERROR"] == "block"
    assert reviewer["environment"]["SFORGE_LLM_JUDGE_MODE"] == "shadow"
    assert reviewer["build"]["args"]["REVIEW_AGENT"] == "claude-code"
    assert reviewer["build"]["args"] == services["review-egress"]["build"]["args"]
    assert services["judge"]["environment"]["INFRATHON_REVIEW_MODE"] == "shadow"
    for value in ("fixture-review-key", "fixture-model", "https://review.invalid"):
        assert value not in json.dumps(services)
        assert value not in json.dumps(reviewer["build"])


@pytest.mark.parametrize("mode,engine", [("off", "agent"), ("enforce", "api")])
def test_no_cli_install_for_api_or_disabled_review(tmp_path, mode, engine):
    # The invalid agent would fail before invoking npm if the skip broke.
    subprocess.run(["sh", REVIEW / "build_agent_runtime.sh", "invalid", "", tmp_path],
                   check=True, timeout=5, env={"PATH": os.environ["PATH"],
                                               "REVIEW_MODE": mode, "REVIEW_ENGINE": engine})
    assert not list(tmp_path.iterdir())
