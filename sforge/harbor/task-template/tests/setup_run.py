#!/usr/bin/env python3
"""Prepare a local run of this task. Only invoke Harbor for lint and dry-run."""

from dataclasses import dataclass, field
import getpass
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from urllib.parse import urlsplit
import warnings

import port_setup
import prepare_assets

try:
    import yaml
    from dotenv import dotenv_values
except ImportError:
    sys.exit("Activate the Python environment with harbor==0.28.0 first.")

TASK = Path(__file__).resolve().parents[1]
CONFIG = Path("tests/configs")
PORT = prepare_assets.PORT
PROFILES = {"0": "check", "1": "oracle", "2": "codex", "3": "claude-code"}
BASES = {"codex": "https://api.openai.com/v1", "claude-code": "https://api.anthropic.com"}
ROUTES = {"codex": "/responses", "claude-code": "/v1/messages"}
MODELS = {"codex": "gpt-6.2-sol", "claude-code": "claude-fable-5-2"}


@dataclass(frozen=True)
class Access:
    harness: str
    model: str
    effort: str
    base: str  # Empty only for Codex ChatGPT login.
    key_name: str
    identity: bytes = field(repr=False)
    path: str = ""
    use_env: bool = False

    def describe(self):
        destination = self.base + ROUTES[self.harness] if self.base else "ChatGPT auth.json"
        return f"{self.harness}  {self.model}  effort={self.effort}  → {destination}"


def ask(label, default=""):
    hint = f" [{default}]" if default else ""
    return input(f"{label}{hint} > ").strip() or default


def filesafe(path):
    value = str(path)
    if any(c in value for c in "\n\r\x00$"):
        raise ValueError("The file path must not contain a newline or $. Use another path.")
    return value


def api_key(data):
    value = data.strip()
    if (not value or not value.isascii() or not value.isprintable() or any(x in value for x in ('"', '\\', '${', ' '))
            or value.startswith(("{", "hf_", "http://", "https://"))
            or re.match(r"[A-Za-z0-9_]*(?:KEY|TOKEN)=", value, re.I)):
        raise ValueError("That is not a usable API key. Enter the key alone on one line, without spaces or quotes. An empty line, "
                         "an assignment (NAME=...), a login JSON, a URL and a Hugging Face token (hf_...) are refused.")
    return value.encode()


def credential(value, *, key_file=False):
    path = Path(value).expanduser().resolve()
    if not path.is_file() or not 0 < path.stat().st_size <= 1024 * 1024:
        raise ValueError("No usable credential file was found. Enter a path only, not the key itself.")
    if path.is_relative_to(TASK):
        raise ValueError("Keep credential files outside the task directory.")
    data = path.read_bytes().strip()
    if key_file:
        try:
            identity = api_key(data.decode("ascii"))
        except UnicodeError:
            raise ValueError("The key file must contain exactly one line with the API key.") from None
    else:
        try:
            auth = json.loads(data)
            token = auth["tokens"]["access_token"]
        except (ValueError, TypeError, KeyError):
            token = None
        if not isinstance(token, str) or not token.strip():
            raise ValueError("A ChatGPT auth.json created by a Codex login is required. To use an API key, enter api.")
        identity = token.strip().encode()
    return filesafe(path), identity


def login_path(role):
    suggested = f"~/.infrathon/{role}/auth.json"
    return suggested if Path(suggested).expanduser().is_file() else ""


def base_url(value, harness, *, reviewer):
    """The two CLIs append different routes. Reject secrets and full request URLs."""
    url = value.rstrip("/")
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        raise ValueError("The API base URL is malformed.") from None
    if (parts.scheme not in {"http", "https"} or not parts.hostname or parts.username is not None
            or not re.fullmatch(r"[A-Za-z0-9._:\[\]-]+", parts.netloc) or port == 0
            or parts.netloc.endswith(":") or not re.fullmatch(r"[/A-Za-z0-9._~+%-]*", parts.path)
            or not url.isprintable() or "?" in url or "#" in url
            or re.search(r"/(?:sk-|hf_|github_pat_)[A-Za-z0-9_-]{12,}", url)
            or url.lower().endswith(("/responses", "/messages", "/chat/completions"))):
        raise ValueError("Enter an http(s) base URL without credentials, query parameters or a request endpoint.")
    if parts.hostname == "localhost" or re.fullmatch(r"127(\.\d+){3}|0\.0\.0\.0|::1", parts.hostname):
        raise ValueError("Work and the Reviewer run in containers, where this address is the container itself. "
                         "Enter an address that other machines can reach.")
    if harness == "codex" and parts.hostname == "api.openai.com" and parts.path != "/v1":
        raise ValueError("The OpenAI API base URL is https://api.openai.com/v1.")
    if harness == "claude-code" and parts.path.endswith("/v1"):
        raise ValueError("Claude Code appends /v1/messages. Remove the trailing /v1.")
    if reviewer and parts.scheme == "https" and port not in (None, 443):
        raise ValueError("The Reviewer's HTTPS proxy supports port 443 only.")
    return parts.geturl()


def read_key(role, key_name, host):
    options = f", env to use {key_name}" if role == "work" else ""
    source = ask(f"Key source (do not paste the key here): press Enter for hidden input{options}, or the path of a key file outside the task directory")
    if not source:
        with warnings.catch_warnings():
            warnings.simplefilter("error", getpass.GetPassWarning)
            try:
                key = getpass.getpass(f"{role} API key (hidden) > ")
            except getpass.GetPassWarning:
                raise ValueError("This terminal cannot hide input. Use a key file instead.") from None
        return "", api_key(key), False
    if source.lower() == "env" and role == "work":
        if not host.get(key_name):
            raise ValueError(f"{key_name} is not set.")
        return "", api_key(host[key_name]), True
    path, key = credential(source, key_file=True)
    return path, key, False


def access(role, harness, host):
    print(f"\n{role.title()} · {harness}")
    login = "api"
    if harness == "codex":
        login = ask("Path to the Codex auth.json, or api to use an API key", login_path(role) or "api")
    base, key_name, use_env = "", "", False
    if login.lower() == "api":
        route = ROUTES[harness]
        variable = "OPENAI_BASE_URL" if harness == "codex" else "ANTHROPIC_BASE_URL"
        if role == "reviewer":
            variable = "SFORGE_LLM_JUDGE_API_BASE_URL"
        default = BASES[harness]
        if host.get(variable):
            # Don't echo an inherited URL that might contain a token.
            try:
                default = base_url(host[variable], harness, reviewer=role == "reviewer")
            except ValueError:
                default = ""
                print(f"{variable} is invalid. Enter the base URL by hand.")
        base = base_url(ask(f"API Base URL (the CLI appends {route})", default),
                        harness, reviewer=role == "reviewer")
        if role == "work" and PORT["launcher"] == "concurrent-serving" and (
                not base.startswith("https://") or urlsplit(base).port not in (None, 443)):
            raise ValueError("In this task Work reaches only public https addresses on port 443.")
        print(f"Endpoint  {base}{route}")
        if base.startswith("http://"):
            print("Note: HTTP sends credentials in clear text. Use it on trusted networks only.")
        key_name = "OPENAI_API_KEY" if harness == "codex" else "ANTHROPIC_API_KEY"
        if harness == "claude-code" and base != BASES[harness]:
            header = ask("Authentication: x-api-key or bearer", "x-api-key").lower()
            if header not in {"x-api-key", "bearer"}:
                raise ValueError("Claude Code authentication must be x-api-key or bearer.")
            if header == "bearer":
                key_name = "ANTHROPIC_AUTH_TOKEN"
        path, identity, use_env = read_key(role, key_name, host)
    else:
        path, identity = credential(login)

    custom = bool(base and base != BASES[harness])
    model = ask("Model ID", "" if custom else MODELS[harness])
    if not custom:
        model = model.removeprefix("openai/" if harness == "codex" else "anthropic/")
    if (len(model) > 256 or model.startswith(("sk-", "hf_")) or model.encode() == identity
            or not all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:@+-]*", part) for part in model.split("/"))):
        raise ValueError("Enter a model ID the platform supports, not a URL or a key.")
    default = ("auto" if custom else "max" if role == "work" else
               "auto" if harness == "claude-code" else "xhigh")
    levels = ["auto", "low", "medium", "high", "xhigh", "max"]
    if harness == "codex":
        levels += ["minimal", "none"]
    effort = ask("Reasoning effort " + "/".join(levels), default).lower()
    if effort not in levels:
        raise ValueError("That reasoning effort is not one of the options.")
    return Access(harness, model, effort, base, key_name, identity, path, use_env)


def reviewed_job(work, review, settings, folder):
    job = yaml.safe_load((CONFIG / f"{work.harness}.yaml").read_text())
    agent, = job["agents"]
    provider = agent["model_name"].split("/", 1)[0]
    agent["model_name"] = f"{provider}/{work.model}"
    # Harbor treats a missing Claude option as "read CLAUDE_CODE_EFFORT_LEVEL".
    # An explicit null suppresses that fallback and emits no CLI effort flag.
    agent["kwargs"]["reasoning_effort"] = None if work.effort == "auto" else work.effort
    # The job selects the endpoint and key name. Never put a key in Harbor's
    # job config, agent.env, CLI arguments or Compose build arguments.
    if work.base:
        agent.update(base_url=work.base, model_api_key_name=work.key_name)
        if not work.use_env:
            settings[work.key_name] = work.identity.decode()
        if work.harness == "claude-code":
            for tier in ("HAIKU", "SONNET", "OPUS", "FABLE"):
                settings[f"ANTHROPIC_DEFAULT_{tier}_MODEL"] = work.model
            settings["CLAUDE_CODE_SUBAGENT_MODEL"] = work.model
    review_path = review.path
    if review.base and not review_path:
        target = folder / "reviewer.key"
        save(target, review.identity.decode() + "\n")
        review_path = filesafe(target)
    settings.update(
        CODEX_AUTH_JSON_PATH="" if work.base else work.path,
        CODEX_FORCE_AUTH_JSON="false",
        OPENAI_BASE_URL="", OPENAI_API_BASE="", ANTHROPIC_BASE_URL="", ANTHROPIC_API_BASE="",
        CLAUDE_FORCE_OAUTH="false", CLAUDE_CODE_OAUTH_TOKEN="",
        CLAUDE_CODE_USE_BEDROCK="0", AWS_BEARER_TOKEN_BEDROCK="",
        SFORGE_LLM_JUDGE_MODE="enforce",
        SFORGE_LLM_JUDGE_ENGINE="agent",
        SFORGE_LLM_JUDGE_AGENT=review.harness,
        SFORGE_LLM_JUDGE_MODEL=review.model,
        SFORGE_LLM_JUDGE_REASONING_EFFORT=review.effort,
        SFORGE_LLM_JUDGE_ON_ERROR="block",
        SFORGE_LLM_JUDGE_CODEX_AUTH_JSON="" if review.base else review_path,
        SFORGE_LLM_JUDGE_API_KEY_FILE=review_path if review.base else "",
        SFORGE_LLM_JUDGE_API_BASE_URL=review.base,
        INFRATHON_REVIEW_CLAUDE_HEADER={"ANTHROPIC_AUTH_TOKEN": "bearer", "ANTHROPIC_API_KEY": "x-api-key"}.get(
            review.key_name, ""),
        INFRATHON_REVIEW_AGENT_RUNTIME="", INFRATHON_REVIEW_AGENT_VERSION="",
        INFRATHON_REVIEWER_IMAGE="",
        INFRATHON_REVIEW_API_KEY="",
    )
    return yaml.safe_dump(job, allow_unicode=True, sort_keys=False)


def save(path, text):
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / "new"
        staged.write_text(text, encoding="utf-8")
        staged.chmod(0o600)
        os.replace(staged, path)


def write_settings(path, settings):
    save(path, "".join(f"{key}={json.dumps(value, ensure_ascii=False)}\n"
                       for key, value in settings.items()))


def configure_review(profile, settings):
    host = {**dotenv_values(".env.local"), **os.environ}
    print("Use separate credentials for the two sides. Enter keys only at a (hidden) prompt.")
    print(f"Each run creates a new private directory under ~/.infrathon/{PORT['launcher']}/. "
          "Keys entered at a hidden prompt and a Work key read from a file are stored there in clear text.")
    work = access("work", profile, host)
    harness = ask("Reviewer harness (1 codex, 2 claude-code)", "codex").lower()
    harness = {"1": "codex", "2": "claude-code"}.get(harness, harness)
    if harness not in BASES:
        raise ValueError("The Reviewer must be codex or claude-code.")
    review = access("reviewer", harness, host)
    if work.identity == review.identity:
        raise ValueError("Work and review need two separate credentials. The same token cannot be used for both.")
    print(f"\nWork      {work.describe()}\nReviewer  {review.describe()}\nReview    enforce + block")
    if work.use_env:
        print(f"Keep the Work credential {work.key_name} set in the same terminal when you start the run.")

    # Keep the entire pair together. Reconfiguring cannot retarget a previous
    # command's credentials, even when the same harness is used twice.
    folder = port_setup.run_directory(TASK, profile)
    try:
        job_file, env_file = folder / "job.yaml", folder / "run.env"
        save(job_file, reviewed_job(work, review, settings, folder))
        port_setup.session(settings, folder, filesafe)
        write_settings(env_file, settings)
        command = ["harbor", "run", "-c", str(job_file), "--env-file", str(env_file)]
        check(command + ["--dry-run"])
        return port_setup.start_command(command)
    except BaseException:
        shutil.rmtree(folder)
        raise


def restricted_solution():
    # Docker Compose uploads files as root, preserving the host's permission
    # bits. After an umask 077 extraction the ordinary agent cannot read them.
    solution = TASK / "solution"
    if not (solution / "solve.sh").is_file():
        raise ValueError("solution/solve.sh is missing. Use the complete task package.")
    if solution.is_symlink():
        raise ValueError("Refusing a symlinked solution directory")
    restricted = False
    for path in solution.rglob("*"):
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise ValueError("Expected only ordinary files in solution/")
        needed = 0o005 if path.is_dir() or path.name == "solve.sh" else 0o004
        restricted |= (path.stat().st_mode & needed) != needed
    return restricted


def oracle_task():
    if not restricted_solution():
        return "."
    from harbor.publisher.packager import Packager

    # Stage just the published task in a private parent. Do not chmod a user's
    # checkout, upload host settings or give the Oracle a privileged account.
    digest, files = Packager.compute_content_hash(TASK)
    private = port_setup.run_directory(TASK, "oracle-copy")
    dest = private / TASK.name
    try:
        for src in files:
            rel = src.relative_to(TASK)
            if src.resolve() != src or not src.is_file():
                raise ValueError(f"Unexpected file in Oracle package: {rel}")
            target = dest / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, target)
            executable = (src.stat().st_mode & 0o111 or
                          rel.as_posix() in {"solution/solve.sh", "tests/test.sh", "environment/_infrathon/sforge-submit"})
            target.chmod(0o755 if executable else 0o644)
        for path in (dest / "solution").rglob("*"):
            if path.is_dir():
                path.chmod(0o755)
        if Packager.compute_content_hash(dest)[0] != digest:
            raise ValueError("The staged Oracle task does not match the original task")
    except BaseException:
        shutil.rmtree(private)
        raise
    print("Prepared a copy of the reference solution in a private directory and kept the permissions of the original. You can delete it after the evaluation:", private)
    return filesafe(dest)


def configure(profile):
    settings = port_setup.settings(ask, filesafe, profile)
    if profile != "oracle":
        return configure_review(profile, settings)
    settings["SFORGE_LLM_JUDGE_MODE"] = "off"
    folder = port_setup.run_directory(TASK, profile)
    try:
        env_file = folder / "oracle.env"
        port_setup.session(settings, folder, filesafe)
        write_settings(env_file, settings)
        command = ["harbor", "run", "-p", oracle_task(), "-a", "oracle", "--env-file", str(env_file)]
        command += port_setup.oracle_args()
        check(command + ["--dry-run"])
        return port_setup.start_command(command)
    except BaseException:
        shutil.rmtree(folder)
        raise


def check(command):
    env = {**os.environ, "COLUMNS": "400"}  # keep each message on one line
    if "--env-file" not in command:
        env["SFORGE_LLM_JUDGE_MODE"] = "off"
    result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=100)
    if result.returncode:
        # The table of a dry run shows the end of a key, its final message never does.
        lines = (result.stdout + result.stderr).strip().splitlines() or ["no output"]
        if command[1] != "lint":
            lines = [next((line for line in lines if line.startswith("Dry run failed")), lines[-1])]
        raise ValueError(f"`harbor {command[1]}` did not pass:\n" + "\n".join(lines))


def docker_ready():
    """Harbor's lint needs Docker Compose and its dry run a reachable daemon."""
    for command, hint in ((["docker", "compose", "version"], "Install Docker Engine with Docker Compose 2.35 or newer."),
                          (["docker", "info"], "Start the Docker daemon, or use an account that may use it.")):
        try:
            ready = subprocess.run(command, capture_output=True, timeout=30).returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            ready = False
        if not ready:
            raise ValueError(f"`{' '.join(command)}` failed. Every option needs Docker, option 0 too. {hint}")


def main():
    if len(sys.argv) > 1:
        print("Run python tests/setup_run.py from the downloaded task directory, then choose 0–3.")
        return
    if Path.cwd().resolve() != TASK:
        raise ValueError(f"Change into the task directory first: cd {shlex.quote(str(TASK))}")
    if not shutil.which("harbor"):
        raise ValueError("Activate the Python environment that has Harbor 0.28.0 first.")
    print("Setup only. No GPU or model is started.")
    print("0 Check only                1 Reference solution (no model, real evaluation)")
    print(f"2 Codex as Work             3 Claude Code as Work ({PORT['budget_hours']} h)")
    print("After 2 or 3, choose Codex or Claude Code for the review separately.")
    profile = PROFILES.get(ask("Choose", "0"))
    if profile is None:
        raise ValueError("Enter 0, 1, 2 or 3.")
    docker_ready()
    if profile == "check":
        if restricted_solution():
            print("The reference solution's permissions are restricted. Use option 1 to prepare a private copy, then run the command it prints.")
        check(["harbor", "lint", ".", "--select", "ALL"])
        check(["harbor", "run", "-p", ".", "-a", "oracle", "--dry-run"])
        print("✓ lint + dry-run. GPU, data and model access were not checked. Run the wizard again and choose 1, 2 or 3.")
        return
    command = configure(profile)
    if profile != "oracle":
        print("Check the addresses of both sides. Model access, the API and the quota have not been verified. A real run can incur costs.")
    print("✓ dry-run. Nothing has started. To start, run this in the same directory and terminal:")
    prefix = "cd " + shlex.quote(str(TASK)) + " && " if os.getenv("INFRATHON_FROM_REPO") == "1" else ""
    print(prefix + shlex.join(command))


def explain(exc):
    """Messages written by this task's own scripts are shown, other errors only by type."""
    if isinstance(exc, prepare_assets.assets.AssetError):
        message = str(exc)
        if "from dataset" in message:
            message += ("\nRequest access to https://huggingface.co/datasets/Infrathon/Infrathon and log in with "
                        "hf auth login, or enter a local copy of the dataset.")
        return message
    if isinstance(exc, subprocess.CalledProcessError):
        # The helper has printed its own reason.
        command = [Path(str(part)).name for part in exc.cmd if not str(part).startswith("-")]
        return f"{' '.join(command[:2])} failed. See the messages above."
    if isinstance(exc, EOFError):
        return "The input ended before the last question. Nothing was started."
    if isinstance(exc, KeyboardInterrupt):
        return "Interrupted. Nothing was started."
    if isinstance(exc, OSError) and exc.strerror:
        return f"{exc.strerror}: {exc.filename}" if exc.filename else exc.strerror
    return str(exc) if isinstance(exc, ValueError) else type(exc).__name__


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, EOFError, KeyboardInterrupt, subprocess.SubprocessError,
            prepare_assets.assets.AssetError, yaml.YAMLError) as exc:
        sys.exit(f"Setup stopped. {explain(exc)}")
