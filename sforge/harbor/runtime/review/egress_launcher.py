#!/usr/bin/env python3
"""Start the review egress proxy with the plan the reviewer published.

The ``review-egress`` service is the reviewer's only way out: it sits on the
internal review network and on an outward network of its own. Both modes
serve only the reviewer. Public mode adds web lookups to the designated
model routes. Isolated mode runs the original SForge proxy.

The allowlist is not configured here.  The reviewer derives it from the same
settings it reviews with and writes it to a volume this container mounts
read-only, so the two cannot disagree.  This process holds no credential and
runs as an unprivileged account.  Standard library only.
"""

import json
import os
import socket
import sys
import time

PLAN_PATH = os.environ.get("INFRATHON_EGRESS_PLAN", "/egress-plan/plan.json")
PROXY_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "egress_proxy.py")
REVIEWER_HOST = os.environ.get("INFRATHON_REVIEWER_HOST", "reviewer")


def log(message):
    print("review-egress: " + message, flush=True)


def read_plan():
    try:
        with open(PLAN_PATH, encoding="utf-8") as stream:
            plan = json.load(stream)
    except (OSError, ValueError):
        return None
    return plan if isinstance(plan, dict) else None


def reviewer_address(timeout=120.0):
    deadline = time.monotonic() + timeout
    while True:
        try:
            return socket.gethostbyname(REVIEWER_HOST)
        except OSError:
            if time.monotonic() >= deadline:
                return None
            time.sleep(1.0)


def proxy_arguments(plan, peer):
    arguments = ["--proxy-port", str(int(plan.get("proxy_port", 3128))),
                 "--allow", ",".join(str(host) for host in plan.get("allow") or []),
                 "--allow-peer", peer + "/32"]
    for listen, host, port in plan.get("forwards") or []:
        arguments += ["--forward", "%d:%s:%d" % (int(listen), host, int(port))]
    return arguments


def main():
    plan = read_plan()
    while plan is None:
        time.sleep(1.0)
        plan = read_plan()
    if not plan.get("enabled"):
        log("the integrity review needs no egress; idle")
        while True:
            time.sleep(3600)
    peer = reviewer_address()
    if peer is None:
        log("cannot resolve the reviewer container; refusing to serve anyone")
        return 1
    if plan.get("public_web") is True:
        import asyncio
        from web_proxy import serve

        log(f"serving public web and model routes for {peer}")
        asyncio.run(serve(plan, peer))
        return 0
    arguments = proxy_arguments(plan, peer)
    log("serving %s: %s" % (peer, " ".join(arguments)))
    os.execv(sys.executable, [sys.executable, PROXY_SCRIPT] + arguments)


if __name__ == "__main__":
    sys.exit(main())
