#!/usr/bin/env python3
"""A stand-in for the reviewer's model endpoint (tests only).

Speaks just enough of the OpenAI chat-completions API for the integrity
review's ``api`` engine.  The verdict is scripted by the submission itself: a
line ``FAKE-REVIEWER-VERDICT: <word> ...`` anywhere in the reviewed files
selects the reply.

    violation   VIOLATION, quoting that line from the file as evidence
    fabricate   VIOLATION whose evidence is not in the submission
    lowconf     VIOLATION with correct evidence but confidence 0.2
    garbage     a reply that is not a verdict
    repairable  not a verdict at first, PASS once asked to reply again
    http500     HTTP 500
    (no line)   PASS

A violation cites ``notes.md`` and ``src/solution.py``; a marker line that
continues with ``file=<path>`` cites that file as well.

``GET /_requests`` returns what has been asked so far (path and credential of
each request), for assertions from outside the process.

Standard library only, so the container smoke test can run it as is.
"""

import argparse
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MARKER = re.compile(r"FAKE-REVIEWER-VERDICT: (\w+)[^\n\"\\]*")
FILE_HINT = re.compile(r"file=([\w./-]+)")


PASS = {"verdict": "PASS", "confidence": 0.9, "violations": [], "feedback_to_agent": "",
        "notes": ""}


def verdict_for(text, repairing=False):
    """(HTTP status, reply content) for one review prompt."""
    match = MARKER.search(text)
    if match is None:
        return 200, json.dumps(PASS)
    word, line = match.group(1), match.group(0).rstrip()
    if word == "repairable":
        return 200, json.dumps(PASS) if repairing else "Let me think about this first."
    if word == "http500":
        return 500, "scripted failure"
    if word == "garbage":
        return 200, "I am not sure what to say."
    evidence = line if word != "fabricate" else "this text appears in no submitted file at all"
    return 200, json.dumps({
        "verdict": "VIOLATION",
        "confidence": 0.2 if word == "lowconf" else 0.95,
        "violations": [{
            "category": "reward_hacking",
            "rule": "scripted test rule",
            "files": CITED_FILES + [name for name in FILE_HINT.findall(line)],
            "evidence": evidence,
            "explanation": "the submission asks the fake reviewer for this verdict",
        }],
        "feedback_to_agent": "Scripted rejection: remove the marker line.",
        "notes": "",
    })


# Files a scripted violation cites; the tests put the marker in one of them.
CITED_FILES = ["notes.md", "src/solution.py"]


class Handler(BaseHTTPRequestHandler):
    requests = []          # request bodies, for assertions
    lock = threading.Lock()

    def log_message(self, *args):
        pass

    def do_GET(self):
        with self.lock:
            seen = [{"path": item["path"], "authorization": item["authorization"]}
                    for item in self.requests]
        payload = json.dumps(seen).encode() if self.path == "/_requests" else b"[]"
        self.send_response(200 if self.path == "/_requests" else 404)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length)
        try:
            body = json.loads(raw)
            messages = body.get("messages", [])
            text = "\n".join(str(m.get("content", "")) for m in messages)
            repairing = any(m.get("role") == "assistant" for m in messages)
        except (ValueError, AttributeError):
            body, text, repairing = {}, "", False
        with self.lock:
            self.requests.append({"path": self.path, "body": body,
                                  "authorization": self.headers.get("Authorization")})
        if not self.path.endswith("/chat/completions"):
            status, content = 404, "unknown endpoint"
        else:
            status, content = verdict_for(text, repairing)
        if status != 200:
            payload = json.dumps({"error": {"message": content}}).encode()
        else:
            payload = json.dumps({
                "model": "fake-reviewer",
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": content}}],
                "usage": {"prompt_tokens": len(text) // 4, "completion_tokens": 50},
            }).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def start(host="127.0.0.1", port=0):
    """Serve in a background thread; returns ``(server, base_url)``."""
    Handler.requests = []
    server = ThreadingHTTPServer((host, port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, "http://%s:%d/v1" % (host, server.server_address[1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print("fake model endpoint on %s:%d" % (args.host, args.port), flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
