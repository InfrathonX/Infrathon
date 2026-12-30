"""Reviewer sidecar: the SForge LLM integrity review, run for the Judge.

SForge starts a disposable CPU-only container per review, built from the
task's Judge image, and drives it from the host.  A Harbor trial cannot start
containers, so the review lives in one long-running ``reviewer`` service of
the agent environment instead:

* its image is the task's Judge image *without* the hidden data, plus the
  agent's starting files (taken from the Work image at build time) and an
  agent CLI under ``/opt/agent-runtime``;
* its only route out is the review-egress sidecar. The agent can look up
  public documentation unless the operator selects isolated review;
* it shares no volume with the Work container.  The Judge hands it archives
  through ``/infrathon/review-in`` and reads decisions from
  ``/infrathon/review-out``.

What is reviewed, how the prompt is built, how a verdict is parsed, how its
evidence is checked and how votes are combined is the SForge harness code
(``sforge/harness/llm_judge``, see ``UPSTREAM.json``), unchanged.  This module
supplies the two things that code expects from its host: a task description
and a sandbox to run the reviewer agent in.

The sandbox is this container.  Before every reviewer session the container
is returned to its image state (same mechanism as the Judge between rounds:
every non-root process killed, every location the unprivileged account can
write restored), so a session cannot influence the next one.  The daemon runs
as root and keeps the submission it verifies evidence against, the decision
logic and the exchange volumes out of the unprivileged account's reach; the
reviewer agent runs as ``agent``.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import pwd
import re
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Mapping, Optional

from . import archive as archive_rules
from .reset import Pristine, become_subreaper, stop_candidate_processes
from .review_web import ReviewWebAccess, WEB_GUIDANCE
from .spec import REVIEW_HEARTBEAT_NAME, REVIEW_IN_DIR, REVIEW_OUT_DIR, REVIEW_READY_NAME
from .transport import atomic_write_json, make_private_parent, read_json_file, read_regular_file

REVIEW_HOME = "/opt/infrathon/review"
LIB_DIR = REVIEW_HOME + "/lib"            # vendored sforge package
SITE_DIR = REVIEW_HOME + "/site"          # its two dependencies (PyYAML, requests)
TASK_DIR = REVIEW_HOME + "/task"          # task.json and llm_judge/POLICY.md
BASELINE_ROOT = REVIEW_HOME + "/baseline"  # the Work image's files, by absolute path
AGENT_RUNTIME_DIR = "/opt/agent-runtime"
AUDIT_DIR = "/var/lib/infrathon/review"   # exported as a Harbor artifact
STATE_DIR = "/var/lib/infrathon/review-state"
SECRETS_DIR = "/run/infrathon/review"     # optional read-only mounts
EGRESS_PLAN_PATH = "/infrathon/egress-plan/plan.json"
EGRESS_HOST = "review-egress"
REQUEST_RE = re.compile(r"^req-([0-9a-f]{32})\.json$")
ROUND_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
ENV_PREFIX = "SFORGE_LLM_JUDGE_"
# Settings that name host paths or belong to the compose file, not to the
# process inside this container.
HOST_ONLY_SETTINGS = ("AGENT_RUNTIME_DIR", "CODEX_AUTH_JSON", "API_KEY_FILE", "API_KEY_ENV",
                      "POLICY_DIR", "IMAGE", "NETWORK", "WEB_SEARCH", "CPU_LIMIT", "MEM_LIMIT",
                      "CONCURRENCY")
API_KEY_ENV = "INFRATHON_REVIEW_API_KEY"
SCAN_INTERVAL = 0.5
# The Judge takes the daemon to be gone when this file stops being refreshed.
HEARTBEAT_INTERVAL = 5.0

logger = logging.getLogger("infrathon.reviewer")


@dataclasses.dataclass
class Layout:
    """Where the daemon finds things; the defaults are the image layout."""

    task_dir: str = TASK_DIR
    baseline_root: str = BASELINE_ROOT
    agent_runtime_dir: str = AGENT_RUNTIME_DIR
    audit_dir: str = AUDIT_DIR
    state_dir: str = STATE_DIR
    secrets_dir: str = SECRETS_DIR
    in_dir: str = REVIEW_IN_DIR
    out_dir: str = REVIEW_OUT_DIR
    egress_plan_path: str = EGRESS_PLAN_PATH
    egress_host: str = EGRESS_HOST


def add_upstream_to_path() -> None:
    for directory in (SITE_DIR, LIB_DIR):
        if os.path.isdir(directory) and directory not in sys.path:
            sys.path.insert(0, directory)


def _secret_file(path: str) -> Optional[Path]:
    """A mounted secret, or None for the placeholder used when none is given."""
    try:
        info = os.stat(path)
    except OSError:
        return None
    return Path(path) if stat.S_ISREG(info.st_mode) and info.st_size > 0 else None


def load_config(environ: Mapping[str, str], layout: Layout):
    """The upstream ``LLMJudgeConfig`` for this container.

    Every ``SFORGE_LLM_JUDGE_*`` variable means what it means for
    ``sforge serve`` (docs/LLM_JUDGE.md of the Infrathon repository), except
    the ones that describe the host: credentials arrive as mounted files or
    as ``INFRATHON_REVIEW_API_KEY``, the agent runtime is part of the image,
    and the compose file owns image, network and limits. ReviewWebAccess
    consumes the Harbor-specific NETWORK and WEB_SEARCH settings separately.
    """
    from sforge.harness.llm_judge.config import load_llm_judge_config

    settings = {key: value for key, value in environ.items() if key.startswith(ENV_PREFIX)}
    for suffix in HOST_ONLY_SETTINGS:
        settings.pop(ENV_PREFIX + suffix, None)
    overrides: Dict[str, Any] = {"network": "platform", "concurrency": 1}
    key_file = _secret_file(os.path.join(layout.secrets_dir, "api_key"))
    if key_file is not None:
        overrides["api_key_file"] = key_file
    elif environ.get(API_KEY_ENV, "").strip():
        overrides["api_key_env"] = API_KEY_ENV
    auth_json = _secret_file(os.path.join(layout.secrets_dir, "codex_auth.json"))
    if auth_json is not None:
        overrides["codex_auth_json"] = auth_json
    if os.path.isfile(os.path.join(layout.agent_runtime_dir, ".sforge-agent-runtime.json")):
        overrides["agent_runtime_dir"] = Path(layout.agent_runtime_dir)
    config = load_llm_judge_config(settings, **overrides)
    # The upstream loader defaults an absent effort to "high". The wizard also
    # lets a provider pick its own default, without sending an "auto" literal.
    if config.engine == "agent" and config.reasoning_effort == "auto":
        config = dataclasses.replace(config, reasoning_effort=None)
    return config


def egress_plan(config):
    """Hosts and plain-HTTP relays the configured reviewer has to reach."""
    from sforge.harness.llm_judge.agent_engine import AgentReviewEngine
    from sforge.harness.llm_judge.egress import EgressPlan

    if config.engine == "api":
        urls = [config.api_base_url] if config.api_base_url else []
        return EgressPlan.for_endpoints(urls, chatgpt=False, extra_hosts=config.egress_allow)
    return AgentReviewEngine.egress_plan(config)


def egress_endpoint(plan, host: str):
    from sforge.harness.llm_judge.egress import CONNECT_PORT, FIRST_FORWARD_PORT, EgressEndpoint

    return EgressEndpoint(
        network="review",
        proxy_url=f"http://{host}:{CONNECT_PORT}",
        forward_urls={
            target: f"http://{host}:{FIRST_FORWARD_PORT + index}"
            for index, target in enumerate(plan.forwards)
        },
    )


def egress_plan_record(plan, *, public_web: bool = False) -> Dict[str, Any]:
    from sforge.harness.llm_judge.egress import CONNECT_PORT, FIRST_FORWARD_PORT

    return {
        "schema_version": 1,
        "enabled": True,
        "public_web": public_web,
        "proxy_port": CONNECT_PORT,
        "allow": list(plan.allow_hosts),
        "forwards": [[FIRST_FORWARD_PORT + index, host, port]
                     for index, (host, port) in enumerate(plan.forwards)],
    }


# ── the sandbox the upstream agent engine drives ───────────────────────────


def _account(name: str) -> pwd.struct_passwd:
    return pwd.getpwnam(name)


def _clean_environment() -> Dict[str, str]:
    """The container environment without this runtime's settings and secrets."""
    return {key: value for key, value in os.environ.items()
            if not key.startswith(("INFRATHON_", "SFORGE_", "OPENAI_", "CODEX_", "ANTHROPIC_", "CLAUDE_"))
            and key.lower() not in ("http_proxy", "https_proxy", "no_proxy")}


class LocalReviewSandbox:
    """``ReviewSandbox`` of the upstream agent engine, inside this container.

    A session starts from the image state: opening the sandbox kills whatever
    an earlier session left running and restores every location the reviewer
    account can write.
    """

    def __init__(self, provider: "LocalSandboxProvider") -> None:
        self.provider = provider
        provider.reset()

    def _as_reviewer(self) -> Dict[str, Any]:
        from sforge.harness.llm_judge.agent_engine import REVIEW_USER

        account = _account(REVIEW_USER)
        return {"user": account.pw_uid, "group": account.pw_gid, "extra_groups": [account.pw_gid]}

    def root(self, script: str) -> str:
        from sforge.harness.llm_judge.agent_engine import (ROOT_SCRIPT_TIMEOUT_SECONDS,
                                                           _setup_failed)

        try:
            result = subprocess.run(
                ["/bin/sh", "-c", script], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, env=_clean_environment(), cwd="/",
                timeout=ROOT_SCRIPT_TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired:
            raise _setup_failed("timed out") from None
        output = result.stdout.decode("utf-8", "replace")
        if result.returncode != 0:
            raise _setup_failed(output)
        return output

    def put_tree(self, stream: BinaryIO) -> None:
        """Extract the review workspace at ``/`` (a tar this daemon built)."""
        from sforge.harness.llm_judge.agent_engine import REVIEW_ROOT

        os.makedirs(self.provider.scratch_dir, mode=0o700, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=self.provider.scratch_dir, suffix=".tar") as local:
            shutil.copyfileobj(stream, local, 4 * 1024 * 1024)
            local.flush()
            self.root(f"tar -xf {shlex.quote(local.name)} -C / "
                      "--no-same-owner --no-same-permissions --no-overwrite-dir")
        if self.provider.web.public or self.provider.web.search:
            # Only the reviewer sees these instructions, never the Work agent.
            fd = os.open(os.path.join(REVIEW_ROOT, "PROMPT.md"),
                         os.O_WRONLY | os.O_APPEND | os.O_NOFOLLOW)
            with os.fdopen(fd, "a", encoding="utf-8") as prompt:
                prompt.write(WEB_GUIDANCE)

    def put_private(self, path: str, payload: bytes) -> None:
        """Install a file only the reviewer account can read.

        Written by a process running as that account, so this daemon never
        writes through a directory the account controls.
        """
        from sforge.harness.llm_judge.client import LLMRequestError

        if path.endswith("/.codex/config.toml"):
            payload = self.provider.web.codex_config(payload)
        result = subprocess.run(
            ["/bin/sh", "-c", 'umask 077 && cat > "$1" && chmod 600 "$1"', "sh", path],
            input=payload, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            env=_clean_environment(), cwd="/", timeout=120, **self._as_reviewer(),
        )
        if result.returncode != 0:
            raise LLMRequestError(
                f"could not install {path}: {result.stderr.decode('utf-8', 'replace')[-200:]}",
                retryable=False)

    def model_url(self, url: str) -> str:
        return self.provider.endpoint.rewrite(url)

    def run_agent(self, command: str, *, timeout: int, environment: Dict[str, str]):
        from sforge.harness.agent_runtime import RUNTIME_MOUNT_TARGET
        from sforge.harness.llm_judge.agent_engine import REVIEW_ROOT, REVIEW_USER, RunOutcome

        env = {
            **_clean_environment(),
            **self.provider.environment,
            **environment,
            "USER": REVIEW_USER,
            "LOGNAME": REVIEW_USER,
        }
        if self.provider.engine.config.agent == "claude-code":
            command = self.provider.web.claude_command(command)
            # Upstream supplies the same secret under both names. Gateways can
            # require exactly one header. Preserve the legacy default if unset.
            if self.provider.claude_header == "bearer":
                env.pop("ANTHROPIC_API_KEY", None)
            elif self.provider.claude_header == "x-api-key":
                env.pop("ANTHROPIC_AUTH_TOKEN", None)
        script = f". {RUNTIME_MOUNT_TARGET}/env.sh && cd {REVIEW_ROOT} && {command}"
        started = time.monotonic()
        timed_out = False
        process = subprocess.Popen(
            ["/bin/bash", "-c", script], env=env, cwd=REVIEW_ROOT,
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            start_new_session=True, **self._as_reviewer(),
        )
        try:
            try:
                exit_code = process.wait(timeout=max(1, int(timeout)))
            except subprocess.TimeoutExpired:
                timed_out = True
                process.kill()
                process.wait(timeout=5)
                exit_code = -9
        finally:
            # Nothing the reviewer agent started outlives its turn; a repair
            # turn resumes from the session files, not from a process.
            left = stop_candidate_processes()
            if left:
                raise RuntimeError(f"{len(left)} reviewer process(es) survived cleanup")
        return RunOutcome(exit_code, timed_out, time.monotonic() - started)

    def read(self, path: str, limit: int) -> Optional[bytes]:
        """A file the reviewer account wrote, read with that account's rights."""
        try:
            result = subprocess.run(
                ["head", "-c", str(int(limit)), "--", path], stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=_clean_environment(),
                cwd="/", timeout=120, **self._as_reviewer(),
            )
        except (subprocess.TimeoutExpired, KeyError):
            return None
        return result.stdout if result.returncode == 0 else None

    def close(self) -> None:
        """End of a session: SForge removes the container, this removes
        everything the session left in it (processes, files, the credential
        the agent CLI may have written to its own logs)."""
        try:
            self.provider.reset()
        except Exception as exc:
            # The next session resets again and fails if it cannot.
            logger.warning("review sandbox was not clean after a session: %s", exc)


class LocalSandboxProvider:
    """Sandbox provider for ``AgentReviewEngine``: this container, reset per session."""

    def __init__(self, pristine: Pristine, endpoint, *, web: ReviewWebAccess, scratch_dir: str,
                 image_id: str = "harbor-reviewer", claude_header: str = "") -> None:
        self.pristine = pristine
        self.endpoint = endpoint
        self.web = web
        self.scratch_dir = scratch_dir
        self.image_id = image_id
        self.claude_header = claude_header
        self.engine = None
        self.environment: Dict[str, str] = {
            "NVIDIA_VISIBLE_DEVICES": "void",
            "CUDA_VISIBLE_DEVICES": "",
            "PYTHONDONTWRITEBYTECODE": "1",
            # Web access does not require updates or telemetry.
            "DISABLE_AUTOUPDATER": "1",
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
            **endpoint.environment(),
        }

    def bind(self, engine) -> None:
        from sforge.harness.agent_runtime import runtime_environment

        self.engine = engine
        self.environment.update(runtime_environment(engine.runtime))
        if engine.config.agent == "claude-code":
            if engine.config.reasoning_effort:
                self.environment["CLAUDE_CODE_EFFORT_LEVEL"] = engine.config.reasoning_effort
            if engine.config.api_base_url:
                # Claude Code can make auxiliary requests using a model alias.
                # Keep those on the selected gateway model, as Harbor does in Work.
                for tier in ("HAIKU", "SONNET", "OPUS", "FABLE"):
                    self.environment[f"ANTHROPIC_DEFAULT_{tier}_MODEL"] = engine.config.model
                self.environment["CLAUDE_CODE_SUBAGENT_MODEL"] = engine.config.model

    def reset(self) -> None:
        from sforge.harness.llm_judge.client import LLMRequestError

        left = stop_candidate_processes()
        if left:
            raise LLMRequestError(
                f"{len(left)} process(es) of an earlier review session could not be stopped",
                retryable=False)
        try:
            self.pristine.restore()
        except RuntimeError as exc:
            raise LLMRequestError(f"the review container could not be reset: {exc}",
                                  retryable=False) from exc

    def image_identity(self, task_spec, image_key: str) -> Dict[str, Any]:
        # Changing tool access invalidates earlier verdicts on the same files.
        return {"image_id": self.image_id, "claude_header": self.claude_header, **self.web.describe(),
                "egress_allow": self.engine.config.egress_allow}

    def open(self, task_spec, image: str) -> LocalReviewSandbox:
        return LocalReviewSandbox(self)

    def describe(self) -> Dict[str, Any]:
        return {"sandbox": "harbor-sidecar", **self.web.describe()}

    def close(self) -> None:
        return None


# ── the daemon ─────────────────────────────────────────────────────────────


class ReviewerDaemon:
    def __init__(self, layout: Optional[Layout] = None,
                 environ: Optional[Mapping[str, str]] = None) -> None:
        self.layout = layout or Layout()
        self.environ = dict(os.environ if environ is None else environ)
        self.config = None
        self.task_spec = None
        self.reviewer = None
        self.baseline = None
        self.seen: set = set()
        # Requests must come from the Judge (root in its container).
        self.request_owner: Optional[int] = 0

    # ── start-up ───────────────────────────────────────────────────────────

    def _upstream_commit(self) -> Optional[str]:
        try:
            with open(os.path.join(REVIEW_HOME, "UPSTREAM.json"), encoding="utf-8") as stream:
                return json.load(stream).get("commit")
        except (OSError, ValueError):
            return None

    def prepare(self) -> Dict[str, Any]:
        """Build the reviewer; return the readiness record the Judge reads.

        ``problems`` lists why an enabled review cannot run.  The Judge does
        not start with a non-empty list, so a run never proceeds believing it
        is reviewed when it is not.
        """
        from sforge.harness.agent_runtime import AgentRuntimeError
        from sforge.harness.llm_judge.agent_engine import AgentReviewEngine
        from sforge.harness.llm_judge.bundle import HostDirectoryBaseline
        from sforge.harness.llm_judge.config import LLMJudgeConfigError
        from sforge.harness.llm_judge.egress import EgressError
        from sforge.harness.llm_judge.policy import PolicyError
        from sforge.harness.llm_judge.prompt import PROMPT_VERSION
        from sforge.harness.llm_judge.reviewer import DECISION_VERSION, IntegrityReviewer
        from sforge.harness.task_spec import load_review_task

        layout = self.layout
        problems: List[str] = []
        record: Dict[str, Any] = {
            "schema_version": 1,
            "mode": (self.environ.get(ENV_PREFIX + "MODE") or "enforce").strip().lower(),
            "prompt_version": PROMPT_VERSION,
            "decision_version": DECISION_VERSION,
            "upstream_commit": self._upstream_commit(),
            "problems": problems,
        }
        plan_record: Dict[str, Any] = {"schema_version": 1, "enabled": False}
        try:
            config = load_config(self.environ, layout)
        except LLMJudgeConfigError as exc:
            problems.append(str(exc))
            self._publish_egress_plan(plan_record)
            return record
        record.update({
            "mode": config.mode,
            "on_error": config.on_error,
            "kinds": list(config.kinds),
            "review_timeout_seconds": config.review_timeout_seconds,
            "engine": config.engine,
            "agent": config.agent if config.engine == "agent" else None,
            "model": config.model,
            "votes": config.votes,
            "min_confidence": config.min_confidence,
            "announce": config.announce,
        })
        if not config.enabled:
            self._publish_egress_plan(plan_record)
            return record
        try:
            web = ReviewWebAccess.from_env(self.environ, engine=config.engine)
            claude_header = self.environ.get("INFRATHON_REVIEW_CLAUDE_HEADER", "").strip().lower()
            if claude_header not in {"", "bearer", "x-api-key"}:
                raise ValueError("INFRATHON_REVIEW_CLAUDE_HEADER must be bearer or x-api-key")
        except ValueError as exc:
            problems.append(str(exc))
            self._publish_egress_plan(plan_record)
            return record
        record.update(web.describe())
        try:
            config.check_ready()
        except LLMJudgeConfigError as exc:
            problems.append(str(exc))
        try:
            self.task_spec = load_review_task(os.path.join(layout.task_dir, "task.json"))
            expected = self.environ.get("INFRATHON_EXPECTED_TASK")
            if expected and self.task_spec.task_id != expected:
                raise ValueError("Reviewer image task ID differs from Compose. Rebuild this task.")
        except (OSError, ValueError, KeyError) as exc:
            problems.append(f"review task description is unusable: {exc}")
        endpoint = None
        try:
            plan = egress_plan(config)
            endpoint = egress_endpoint(plan, layout.egress_host)
            plan_record = egress_plan_record(plan, public_web=web.public)
        except EgressError as exc:
            problems.append(str(exc))
        self._publish_egress_plan(plan_record)
        if problems:
            return record

        engine = None
        if config.engine == "agent":
            pristine = Pristine(
                os.path.join(layout.state_dir, "pristine"),
                explicit_paths=(self.task_spec.cwd, "/review"),
                scan=True,
                max_bytes=int(self.environ.get("INFRATHON_REVIEW_RESET_MAX_BYTES")
                              or 2 * 1024 ** 3),
                protected=(layout.state_dir, layout.audit_dir, "/infrathon", "/opt/infrathon",
                           layout.agent_runtime_dir, "/run/infrathon"),
            )
            try:
                roots = pristine.capture()
                logger.info("pristine snapshot covers %d path(s): %s", len(roots), roots)
                provider = LocalSandboxProvider(
                    pristine, endpoint, web=web,
                    claude_header=claude_header,
                    scratch_dir=os.path.join(layout.state_dir, "scratch"),
                    image_id=self.environ.get("INFRATHON_REVIEW_IMAGE_ID") or "harbor-reviewer",
                )
                engine = AgentReviewEngine(config, sandboxes=provider)
                record["agent_version"] = engine.runtime.version
            except (LLMJudgeConfigError, AgentRuntimeError, RuntimeError) as exc:
                problems.append(str(exc))
                return record
        else:
            # One request per verdict, sent by this process through the proxy
            # (HTTPS) or the fixed relay (plain HTTP).
            config = dataclasses.replace(
                config, api_base_url=endpoint.rewrite(config.api_base_url or ""))
            os.environ.update(endpoint.environment())
        self.config = config
        self.reviewer = IntegrityReviewer(
            config,
            tasks_dir=Path(layout.task_dir) / "tasks",
            cache_dir=Path(layout.state_dir) / "cache",
            engine=engine,
        )
        try:
            self.reviewer.validate_tasks([self.task_spec])
            record["policy_sha256"] = self.reviewer.policy_for(self.task_spec).sha256
        except PolicyError as exc:
            problems.append(str(exc))
            return record
        self.baseline = HostDirectoryBaseline(
            Path(layout.baseline_root + self.task_spec.cwd),
            documents_root=Path(layout.baseline_root),
        )
        return record

    def _publish_egress_plan(self, plan: Dict[str, Any]) -> None:
        directory = os.path.dirname(self.layout.egress_plan_path)
        if not os.path.isdir(directory):
            return
        os.chmod(directory, 0o755)
        atomic_write_json(self.layout.egress_plan_path, plan, 0o644)

    def start(self) -> Dict[str, Any]:
        layout = self.layout
        for directory in (layout.audit_dir, layout.state_dir):
            os.makedirs(directory, mode=0o700, exist_ok=True)
            os.chmod(directory, 0o700)
        if os.geteuid() == 0:
            make_private_parent(layout.in_dir, layout.out_dir,
                                os.path.dirname(layout.egress_plan_path))
            if not become_subreaper():
                raise RuntimeError("cannot track orphaned reviewer processes")
        try:
            record = self.prepare()
        except Exception as exc:  # never leave the Judge waiting without a reason
            logger.exception("reviewer start-up failed")
            record = {
                "schema_version": 1,
                "mode": (self.environ.get(ENV_PREFIX + "MODE") or "enforce").strip().lower(),
                "problems": [f"reviewer start-up failed: {type(exc).__name__}: {exc}"],
            }
        # Requests that predate this process belong to no review.
        self.seen.update(self._pending())
        self._start_heartbeat()
        atomic_write_json(os.path.join(layout.out_dir, REVIEW_READY_NAME), record, 0o600)
        logger.info("ready: mode=%s engine=%s model=%s problems=%s", record.get("mode"),
                    record.get("engine"), record.get("model"), record.get("problems"))
        return record

    def _start_heartbeat(self) -> None:
        """Refresh the heartbeat file from a thread of its own, so that a long
        review does not look like a dead daemon and a dead daemon does."""
        path = os.path.join(self.layout.out_dir, REVIEW_HEARTBEAT_NAME)

        def beat() -> bool:
            try:
                atomic_write_json(path, {"pid": os.getpid(), "time": time.time()}, 0o600)
                return True
            except OSError:
                return os.path.isdir(self.layout.out_dir)

        def run() -> None:
            while beat():
                time.sleep(HEARTBEAT_INTERVAL)

        beat()
        threading.Thread(target=run, name="review-heartbeat", daemon=True).start()

    # ── requests ───────────────────────────────────────────────────────────

    def _pending(self) -> List[str]:
        try:
            names = sorted(os.listdir(self.layout.in_dir))
        except OSError:
            return []
        return [m.group(1) for m in (REQUEST_RE.match(name) for name in names) if m]

    def _audit_dir(self, round_id: str) -> Path:
        base = Path(self.layout.audit_dir) / "rounds"
        candidate = base / round_id
        index = 2
        while candidate.exists():
            candidate = base / f"{round_id}.{index}"
            index += 1
        return candidate

    def _failure(self, reason: str, error: Optional[str] = None) -> Dict[str, Any]:
        """The request did not get as far as a review of the submission."""
        return {"status": "error", "reviewed": False, "reason": reason, "error": error,
                "rules": [], "feedback_to_agent": None, "cache_hit": False}

    def review_request(self, request_id: str) -> Dict[str, Any]:
        """Review one request; always returns the record sent to the Judge."""
        import hashlib

        layout = self.layout
        request = read_json_file(os.path.join(layout.in_dir, f"req-{request_id}.json"),
                                 owner_uid=self.request_owner)
        if request is None or request.get("request_id") != request_id:
            return self._failure("the review request is unreadable")
        round_id = str(request.get("round_id") or "")
        name = str(request.get("archive") or "")
        if not ROUND_RE.match(round_id) or name != f"req-{request_id}.tar.gz":
            return self._failure("the review request is malformed")
        try:
            archive = read_regular_file(
                os.path.join(layout.in_dir, name), archive_rules.MAX_TRANSPORT_BYTES,
                owner_uid=self.request_owner, what="review archive")
        except ValueError as exc:
            return self._failure("the review archive is unreadable", str(exc))
        if hashlib.sha256(archive).hexdigest() != request.get("archive_sha256"):
            return self._failure("the review archive does not match its request")
        if self.reviewer is None or self.task_spec is None:
            return self._failure("the reviewer is not configured")
        review = self.reviewer.review(
            task_spec=self.task_spec,
            archive=archive,
            baseline=self.baseline,
            log_dir=self._audit_dir(round_id),
        )
        logger.info("%s: %s (cache_hit=%s, %.1fs)", round_id, review.status, review.cache_hit,
                    review.elapsed_seconds)
        return {
            "review_id": review.review_id,
            "status": review.status,
            "reason": review.reason,
            "error": review.error,
            "rules": review.rules,
            "feedback_to_agent": review.feedback_to_agent,
            "cache_hit": review.cache_hit,
            "model": review.model,
            "elapsed_seconds": review.elapsed_seconds,
            "bundle_digest": review.bundle_digest,
        }

    def handle(self, request_id: str) -> None:
        try:
            record = self.review_request(request_id)
        except Exception as exc:
            logger.error("review %s crashed: %s\n%s", request_id, exc, traceback.format_exc())
            record = self._failure("the integrity review failed internally",
                                   f"{type(exc).__name__}: {exc}"[:500])
        atomic_write_json(os.path.join(self.layout.out_dir, f"res-{request_id}.json"),
                          {"schema_version": 1, "request_id": request_id, "review": record},
                          0o600)

    def serve_forever(self) -> None:
        while True:
            for request_id in self._pending():
                if request_id not in self.seen:
                    self.seen.add(request_id)
                    self.handle(request_id)
            time.sleep(SCAN_INTERVAL)


def main(argv: Optional[List[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    if os.geteuid() != 0:
        print("the reviewer sidecar must run as root", file=sys.stderr)
        return 2
    add_upstream_to_path()
    daemon = ReviewerDaemon()
    daemon.start()
    daemon.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
