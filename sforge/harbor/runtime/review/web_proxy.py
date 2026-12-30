"""Public web access for the reviewer, served only on the review network.

Use the existing proxy's peer checks, model relays and stream handling. Only
operator-configured model routes may target a non-public address. A web lookup
must resolve to public addresses and connect to one of those exact addresses.
"""

from __future__ import annotations

import asyncio
import ipaddress
import re
import signal
import socket
from urllib.parse import urlsplit

if __package__:  # Repository layout
    from sforge.harness.llm_judge import egress_proxy as relay
else:  # Both scripts are installed together in /opt/infrathon-egress.
    import egress_proxy as relay


_LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")
_IPV6_UNICAST = ipaddress.ip_network("2000::/3")


def _public_address(text: str) -> bool:
    addr = ipaddress.ip_address(text)
    if not addr.is_global or addr.is_multicast or addr.is_reserved or addr.is_loopback:
        return False
    if isinstance(addr, ipaddress.IPv6Address):
        return addr in _IPV6_UNICAST and addr.sixtofour is None and addr.teredo is None
    return True


async def open_public(host: str, port: int):
    """Validate the complete DNS answer. Never resolve the name a second time."""
    host = host.lower().removesuffix(".")
    if (port not in (80, 443) or len(host) > 253 or "." not in host
            or not all(_LABEL.fullmatch(part) for part in host.split("."))
            or host.rsplit(".", 1)[1].isdigit()):
        raise PermissionError("a public web hostname is required")
    answers = await asyncio.get_running_loop().getaddrinfo(
        host + ".", port, type=socket.SOCK_STREAM, proto=socket.IPPROTO_TCP)
    if not answers or not all(_public_address(item[4][0]) for item in answers):
        raise PermissionError("non-public web destination")
    for family, _, _, _, address in answers:
        try:
            return await asyncio.open_connection(
                address[0], port, family=family, flags=socket.AI_NUMERICHOST)
        except OSError:
            continue
    raise ConnectionError("public web destination unavailable")


async def _connect(authority: str, allowed: frozenset[str]):
    # Preserve explicit HTTPS model routes and SFORGE_LLM_JUDGE_EGRESS_ALLOW.
    try:
        host, port = relay.parse_connect_target(authority, allowed)
    except (PermissionError, ValueError):
        host, _, port_text = authority.rpartition(":")
        if port_text != "443":
            raise PermissionError("HTTPS requires port 443")
        return await open_public(host, 443)
    return await asyncio.open_connection(host, port)


def _http_request(method: str, target: str) -> tuple[str, bytes]:
    """For plain HTTP, allow read-only lookups and send no proxy credentials."""
    url = urlsplit(target)
    if (method not in ("GET", "HEAD") or url.scheme != "http" or not url.hostname
            or url.username is not None or url.port not in (None, 80)
            or any(ord(c) < 33 or ord(c) > 126 for c in target)):
        raise PermissionError("not a public HTTP lookup")
    path = url.path or "/"
    if url.query:
        path += "?" + url.query
    request = (f"{method} {path} HTTP/1.1\r\nHost: {url.hostname}\r\n"
               "Accept: */*\r\nConnection: close\r\n\r\n")
    return url.hostname, request.encode("ascii")


async def handle_web(reader, writer, allowed, peers):
    if not relay.peer_allowed(writer, peers):
        await relay.close_writer(writer)
        return
    upstream = None
    try:
        request = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 10)
        if len(request) > relay.MAX_HEADER_BYTES:
            raise ValueError("request header is too large")
        method, target, protocol = request.split(b"\r\n", 1)[0].decode("ascii").split()
        if protocol not in ("HTTP/1.0", "HTTP/1.1"):
            raise ValueError("invalid HTTP protocol")
        if method == "GET" and target == "/health":
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 3\r\nConnection: close\r\n\r\nok\n")
            await writer.drain()
        elif method == "CONNECT":
            remote, upstream = await asyncio.wait_for(_connect(target, allowed), 15)
            writer.write(b"HTTP/1.1 200 Connection Established\r\n\r\n")
            await writer.drain()
            await relay.tunnel(reader, writer, remote, upstream)
        else:
            host, header = _http_request(method, target)
            remote, upstream = await asyncio.wait_for(open_public(host, 80), 15)
            upstream.write(header)
            await upstream.drain()
            await asyncio.wait_for(relay.copy_stream(remote, writer), 60)
    except (asyncio.IncompleteReadError, ConnectionResetError, BrokenPipeError):
        pass
    except (OSError, ValueError, asyncio.LimitOverrunError, asyncio.TimeoutError) as exc:
        if upstream is None and not writer.is_closing():
            status = b"403 Forbidden" if isinstance(exc, PermissionError) else b"502 Bad Gateway"
            writer.write(b"HTTP/1.1 " + status + b"\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
    finally:
        if upstream is not None and not upstream.is_closing():
            await relay.close_writer(upstream)
        if not writer.is_closing():
            await relay.close_writer(writer)


async def serve(plan: dict, peer: str) -> None:
    peers = (ipaddress.ip_network(peer + "/32"),)
    allowed = frozenset(name.rstrip(".").lower() for name in plan["allow"])
    servers = [await asyncio.start_server(
        lambda r, w: handle_web(r, w, allowed, peers),
        "0.0.0.0", plan["proxy_port"], limit=relay.MAX_HEADER_BYTES + 1)]
    for listen, host, port in plan["forwards"]:
        servers.append(await asyncio.start_server(
            lambda r, w, h=host, p=port: relay.handle_forward(r, w, h, p, peers),
            "0.0.0.0", listen))
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)
    try:
        await stop.wait()
    finally:
        for server in servers:
            server.close()
