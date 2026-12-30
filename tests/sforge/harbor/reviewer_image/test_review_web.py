"""Reviewer web settings and proxy behaviour. No remote connections or keys."""

import asyncio
import ipaddress
import shlex
import socket
import tomllib
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from infrathon_runtime import reviewer
from infrathon_runtime.review_web import ReviewWebAccess
from review import web_proxy
from sforge.harness.llm_judge.agent_engine import AgentReviewSession
from sforge.harness.llm_judge.egress import EgressEndpoint


def settings(network="", search=""):
    return ReviewWebAccess.from_env({
        "SFORGE_LLM_JUDGE_NETWORK": network, "SFORGE_LLM_JUDGE_WEB_SEARCH": search,
    }, engine="agent")


@pytest.mark.parametrize("network,search,public,live,denied", [
    ("", "", True, True, None),
    ("public", "disabled", True, False, "WebSearch"),
    ("isolated", "", False, False, "WebSearch,WebFetch"),
    ("isolated", "live", False, True, "WebFetch"),
    ("bridge", "1", True, True, None),
    ("platform", "off", False, False, "WebSearch,WebFetch"),
])
def test_review_tools_include_initial_and_repair_turns(network, search, public, live, denied):
    web = settings(network, search)
    assert web == ReviewWebAccess(public=public, search=live)
    session = SimpleNamespace(home="/home/agent", turns=1,
                              config=SimpleNamespace(agent="claude-code", model="test"))
    for message in (None, "repair ' --disallowedTools WebSearch,WebFetch > foo\n$echo"):
        command = AgentReviewSession._command(session, message)
        args = shlex.split(web.claude_command(command))
        if message is not None:
            assert args[args.index("-p") + 1] == message and "--continue" in args
        if denied:
            assert args[args.index("--disallowedTools") + 1] == denied
        else:
            assert "--disallowedTools" not in args
        assert args[args.index("--model") + 1] == "test"
        assert args[-4] == ">" and args[-2] == "2>"


@pytest.mark.parametrize("network", ["public", "isolated"])
@pytest.mark.parametrize("chatgpt", [True, False])
def test_codex_uses_upstream_config_with_requested_search(tmp_path, monkeypatch, network, chatgpt):
    web = settings(network)
    provider = SimpleNamespace(web=web, reset=Mock(), endpoint=EgressEndpoint(network="test"))
    sandbox = reviewer.LocalReviewSandbox(provider)
    monkeypatch.setattr(sandbox, "_as_reviewer", lambda: {})
    # Intercept the write only. Nothing is installed in the real account.
    files = {}

    def capture(command, *, input, **kwargs):
        files[command[-1].split("/")[-1]] = input
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(reviewer.subprocess, "run", capture)
    auth = tmp_path / "auth.json"
    auth.write_bytes(b'{"test": "auth"}')
    config = SimpleNamespace(agent="codex", model="test-model", reasoning_effort="high",
                             codex_auth_json=auth if chatgpt else None,
                             api_base_url="https://api.example.org/v1", read_api_key=lambda: "dummy")
    session = SimpleNamespace(config=config, home="/home/agent", sandbox=sandbox, _exec_env={})
    AgentReviewSession._install_agent_config(session, [])
    result = tomllib.loads(files["config.toml"].decode())
    assert result["web_search"] == ("live" if network == "public" else "disabled")
    assert result["model"] == "test-model" and result["model_reasoning_effort"] == "high"
    if chatgpt:
        assert files["auth.json"] == auth.read_bytes() and not session._exec_env
    else:
        assert result["model_providers"]["sforge-review"]["base_url"] == config.api_base_url
        assert session._exec_env["SFORGE_REVIEW_API_KEY"] == "dummy"


def test_cache_identity_tracks_both_permissions_and_explicit_model_routes():
    def identity(web, allow=()):
        provider = reviewer.LocalSandboxProvider(None, EgressEndpoint(network="test"),
                                                 web=web, scratch_dir="/unused")
        provider.engine = SimpleNamespace(config=SimpleNamespace(egress_allow=allow))
        return provider.image_identity(None, "test")

    public = identity(settings())
    assert public["network"] == "public" and public["web_search"] == "live"
    assert public != identity(settings("isolated", "live"))
    assert public != identity(settings("public", "disabled"))
    assert public != identity(settings(), ("private-model.example",))


@pytest.mark.parametrize("network", ["public", "isolated"])
def test_upstream_format_changes_do_not_silently_change_policy(network):
    with pytest.raises(ValueError, match="Claude Code"):
        settings(network).claude_command('claude -p "test"')
    with pytest.raises(ValueError, match="Codex"):
        settings(network).codex_config(b'model = "test"')


@pytest.mark.parametrize("address", [
    "0.0.0.0", "127.0.0.1", "10.0.0.1", "172.18.0.1", "192.168.1.1", "100.64.0.1",
    "169.254.169.254", "198.18.0.1", "224.0.0.1", "240.0.0.1", "::", "::1",
    "fe80::1", "fd00::2", "ff02::1", "::ffff:127.0.0.1", "64:ff9b::7f00:1", "2002:7f00:1::",
])
def test_web_denies_non_public_addresses(address):
    assert not web_proxy._public_address(address)


def test_proxy_resolves_once_and_connects_to_a_validated_numeric_address(monkeypatch):
    async def check():
        answers = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]
        resolve = AsyncMock(return_value=answers)
        connect = AsyncMock(return_value=("reader", "writer"))
        monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", resolve)
        monkeypatch.setattr(asyncio, "open_connection", connect)
        assert await web_proxy._connect("Docs.Example.org:443", frozenset()) == ("reader", "writer")
        resolve.assert_awaited_once_with("docs.example.org.", 443, type=socket.SOCK_STREAM,
                                         proto=socket.IPPROTO_TCP)
        connect.assert_awaited_once_with("93.184.216.34", 443, family=socket.AF_INET,
                                         flags=socket.AI_NUMERICHOST)
        assert web_proxy._public_address("2606:4700:4700::1111")
        # Even a single private answer invalidates the complete answer set.
        answers.append((socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("fd00::1", 443, 0, 0)))
        with pytest.raises(PermissionError):
            await web_proxy.open_public("docs.example.org", 443)
        assert connect.await_count == 1
        # Explicit operator-provided model endpoints keep their original route.
        await web_proxy._connect("model.internal:443", frozenset(["model.internal"]))
        connect.assert_awaited_with("model.internal", 443)
        assert resolve.await_count == 2

    asyncio.run(check())


def test_proxy_checks_peer_and_limits_plain_http(monkeypatch):
    async def check():
        peers = (ipaddress.ip_network("127.0.0.1/32"),)
        requests = []

        async def origin(reader, writer):
            requests.append(await reader.readuntil(b"\r\n\r\n"))
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")
            await writer.drain()
            await web_proxy.relay.close_writer(writer)

        async def request(data):
            reader, writer = await asyncio.open_connection("127.0.0.1", proxy.sockets[0].getsockname()[1])
            writer.write(data + b"\r\n\r\n")
            await writer.drain()
            try:
                return await reader.read()
            except ConnectionResetError:
                return b""
            finally:
                await web_proxy.relay.close_writer(writer)

        def handle(reader, writer):
            return web_proxy.handle_web(reader, writer, frozenset(), peers)

        async with await asyncio.start_server(handle, "127.0.0.1", 0) as proxy:
            assert b"200 OK" in await request(b"GET /health HTTP/1.1")
            for target in (b"127.0.0.1:443", b"[::1]:443", b"reviewer:443",
                           b"docs.example.org:22", b"admin@public.example:443"):
                assert b"403 Forbidden" in await request(b"CONNECT " + target + b" HTTP/1.1")
            for line in (b"POST http://example.org/", b"GET http://user@example.org/",
                         b"GET http://example.org:8888/", b"GET http://127.0.0.1/"):
                assert b"403 Forbidden" in await request(line + b" HTTP/1.1")
            async with await asyncio.start_server(origin, "127.0.0.1", 0) as site:
                async def local_site(host, port):
                    assert host == "docs.example.org" and port in (80, 443)
                    return await asyncio.open_connection("127.0.0.1", site.sockets[0].getsockname()[1])
                monkeypatch.setattr(web_proxy, "open_public", local_site)
                response = await request(b"GET http://docs.example.org/search?q=api HTTP/1.1\r\n"
                                         b"Proxy-Authorization: secret\r\nHost: wrong")
                assert response.endswith(b"ok")
                assert requests[0].startswith(b"GET /search?q=api HTTP/1.1\r\nHost: docs.example.org\r\n")
                assert b"secret" not in requests[0] and b"wrong" not in requests[0]
                response = await request(b"CONNECT docs.example.org:443 HTTP/1.1\r\n\r\ntest tunnel")
                assert b"200 Connection Established" in response and response.endswith(b"ok")
                assert requests[1] == b"test tunnel\r\n\r\n"
            peers = (ipaddress.ip_network("192.0.2.1/32"),)
            assert not await request(b"GET /health HTTP/1.1")

    asyncio.run(asyncio.wait_for(check(), 5))


@pytest.mark.parametrize("header,expected", [
    ("", {"ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"}),
    ("x-api-key", {"ANTHROPIC_API_KEY"}),
    ("bearer", {"ANTHROPIC_AUTH_TOKEN"}),
])
@pytest.mark.parametrize("effort", ["auto", "medium"])
def test_claude_reviewer_keeps_only_selected_headers(tmp_path, monkeypatch, header, expected, effort):
    (tmp_path / "api_key").write_text("reviewer-only-fixture")
    (tmp_path / ".sforge-agent-runtime.json").write_text("{}")
    layout = reviewer.Layout(agent_runtime_dir=str(tmp_path), secrets_dir=str(tmp_path))
    config = reviewer.load_config({
        "SFORGE_LLM_JUDGE_MODE": "enforce",
        "SFORGE_LLM_JUDGE_ENGINE": "agent",
        "SFORGE_LLM_JUDGE_AGENT": "claude-code",
        "SFORGE_LLM_JUDGE_MODEL": "vendor/review-model",
        "SFORGE_LLM_JUDGE_API_BASE_URL": "https://review.invalid/apps/anthropic",
        "SFORGE_LLM_JUDGE_REASONING_EFFORT": effort,
    }, layout)
    config.check_ready()
    endpoint = EgressEndpoint(network="test")
    provider = reviewer.LocalSandboxProvider(None, endpoint, web=settings(), scratch_dir="/unused",
                                             claude_header=header)
    runtime = SimpleNamespace(agent="claude-code", env_file="/unused", version="test")
    provider.bind(SimpleNamespace(config=config, runtime=runtime))
    assert provider.image_identity(None, "test")["claude_header"] == header
    # Neither the sandbox reset nor the real process collector may touch the test host.
    monkeypatch.setattr(provider, "reset", lambda: None)
    monkeypatch.setattr(reviewer, "stop_candidate_processes", lambda: [])
    monkeypatch.setattr(reviewer, "_clean_environment", lambda: {})
    process = Mock()
    process.wait.return_value = 0
    launch = Mock(return_value=process)
    monkeypatch.setattr(reviewer.subprocess, "Popen", launch)
    sandbox = reviewer.LocalReviewSandbox(provider)
    monkeypatch.setattr(sandbox, "_as_reviewer", lambda: {})
    session = SimpleNamespace(config=config, sandbox=sandbox, home="/home/agent", turns=1, _exec_env={})
    AgentReviewSession._install_agent_config(session, [])
    sandbox.run_agent(AgentReviewSession._command(session, None), timeout=10, environment=session._exec_env)
    env = launch.call_args.kwargs["env"]
    assert {name for name, value in env.items() if value == "reviewer-only-fixture"} == expected
    assert env["ANTHROPIC_BASE_URL"] == config.api_base_url
    assert env["ANTHROPIC_DEFAULT_HAIKU_MODEL"] == env["CLAUDE_CODE_SUBAGENT_MODEL"] == config.model
    assert env.get("CLAUDE_CODE_EFFORT_LEVEL") == (None if effort == "auto" else effort)
    assert "reviewer-only-fixture" not in launch.call_args.args[0][-1]
    assert "review.invalid" in reviewer.egress_plan(config).allow_hosts


def test_codex_gateway_auto_effort_does_not_send_an_unknown_level(tmp_path):
    (tmp_path / "api_key").write_text("test-only")
    (tmp_path / ".sforge-agent-runtime.json").write_text("{}")
    layout = reviewer.Layout(agent_runtime_dir=str(tmp_path), secrets_dir=str(tmp_path))
    config = reviewer.load_config({
        "SFORGE_LLM_JUDGE_MODE": "enforce", "SFORGE_LLM_JUDGE_ENGINE": "agent",
        "SFORGE_LLM_JUDGE_AGENT": "codex", "SFORGE_LLM_JUDGE_MODEL": "review-model",
        "SFORGE_LLM_JUDGE_API_BASE_URL": "https://review.invalid/v1",
        "SFORGE_LLM_JUDGE_REASONING_EFFORT": "auto",
    }, layout)
    config.check_ready()
    sandbox = SimpleNamespace(model_url=lambda url: url, put_private=Mock())
    session = SimpleNamespace(config=config, sandbox=sandbox, home="/home/agent", _exec_env={})
    AgentReviewSession._install_agent_config(session, [])
    parsed = tomllib.loads(sandbox.put_private.call_args.args[1].decode())
    assert "model_reasoning_effort" not in parsed
    assert parsed["model_providers"]["sforge-review"]["base_url"] == "https://review.invalid/v1"
    assert parsed["model_providers"]["sforge-review"]["wire_api"] == "responses"


def test_reviewer_does_not_inherit_model_routing_or_credentials(monkeypatch):
    names = ("OPENAI_BASE_URL", "OPENAI_API_KEY", "ANTHROPIC_BASE_URL", "ANTHROPIC_AUTH_TOKEN",
             "CLAUDE_CODE_OAUTH_TOKEN", "CODEX_HOME", "CODEX_API_KEY")
    for name in names:
        monkeypatch.setenv(name, "unrelated")
    assert not set(names).intersection(reviewer._clean_environment())
