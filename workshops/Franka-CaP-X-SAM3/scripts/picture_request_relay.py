#!/usr/bin/env python3
"""A relay between GaP's picture tool and a hosted model server that refuses
requests under load: it sends a refused request again until it is answered.

Why it exists: GaP's picture tool tries a request three times and then fails
the whole run (open-robot-skills/tools/vlm/tools.py, _MAX_RETRIES = 3, a fixed
constant). On 4 December 2026 Google's free tier refused many requests with
"503 Service Unavailable ... high demand", so runs failed although the model
was never asked. GaP is not edited; instead GAP_VLM_BASE_URL points at this
relay, and the relay points at the hosted server.

What it does with a request (GET or POST, any path):
- It sends the request to <target><path> with the same body and the same
  Authorization and Content-Type headers. It adds and changes nothing, unless
  it is given --key-file: then it replaces the Authorization header with
  "Bearer <key>", the key being read from that file at start, so that a client
  in a container can reach a hosted server without holding the key itself.
- If the server answers with one of the statuses in REFUSED, or sends nothing
  within --per-try seconds, it waits (1, 2, 4, then 8 seconds) and sends the
  same request again.
- It hands the first other answer back as it is: status, body, content type.
- It stops after --deadline seconds per incoming request and hands back the
  last refusal, so that GaP's own time limit of 120 seconds per try holds.

Why a limit per try: on 4 December 2026 Google took seven requests and then
sent nothing. Without a limit per try one silent request used up the whole
deadline and was never sent again. In that job 11 of the 12 requests that
were answered on the first try came back within 15.5 seconds and one took
46.9 seconds; 30 seconds per try leaves three tries inside the deadline.

It prints one line per refusal and one line per answered request. It never
prints a header or a body, so no key and no picture reaches the log.

Usage:
  picture_request_relay.py --target https://host/base --port 11435 [--ready FILE] [--deadline 100] [--per-try 30]

--ready FILE: after the relay listens, it writes the line "listening <port>"
into FILE (a named pipe), so that the caller can wait for that line instead
of sleeping.
"""

from __future__ import annotations

import argparse
import sys
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# Statuses that mean "not now, ask again": too many requests, and the server
# errors a loaded service gives.
REFUSED = frozenset({429, 500, 502, 503, 504})
PAUSES_S = (1.0, 2.0, 4.0, 8.0)
# How long one try may stay without an answer before the request is sent
# again (the reason for the value is in the text at the top).
PER_TRY_S = 30.0
FORWARDED_HEADERS = ("Authorization", "Content-Type")


def read_key(path, name):
    """The value of the line NAME=value in the key file. Never printed."""
    with open(path) as key_file:
        for line in key_file:
            given, sep, value = line.strip().partition("=")
            if sep and given == name and value:
                return value
    raise ValueError(f"the key file has no line {name}=...")


def send_until_answered(method, url, body, headers, deadline_s, pauses_s=PAUSES_S, log=print,
                        per_try_s=PER_TRY_S):
    """Send one request, again after each refusal and after each try that got
    no answer within per_try_s, until it is answered or the deadline has
    passed. Returns (status, body, content type, tries)."""
    started = time.monotonic()
    status, data, content_type = 504, b'{"error": {"message": "relay: no answer from the server"}}', "application/json"
    what = "no try was made"
    tries = 0
    while True:
        remaining = deadline_s - (time.monotonic() - started)
        if remaining <= 0:
            break
        tries += 1
        limit = min(per_try_s, remaining)
        request = urllib.request.Request(url, data=body, method=method, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=limit) as answer:
                status, data, content_type = answer.status, answer.read(), answer.headers.get("Content-Type")
            what = f"HTTP {status}"
        except urllib.error.HTTPError as refusal:
            status, data, content_type = refusal.code, refusal.read(), refusal.headers.get("Content-Type")
            what = f"refused with HTTP {status}"
        except (urllib.error.URLError, TimeoutError, OSError) as failure:
            status = 504
            data = b'{"error": {"message": "relay: no answer from the server"}}'
            content_type = "application/json"
            what = f"no answer within {limit:.1f} s ({type(failure).__name__})"
        if status not in REFUSED:
            break
        pause = pauses_s[min(tries - 1, len(pauses_s) - 1)]
        if time.monotonic() - started + pause >= deadline_s:
            break
        log(f"relay: try {tries}: {what}, sent again after {pause:g} s")
        time.sleep(pause)
    waited = time.monotonic() - started
    if status in REFUSED:
        log(f"relay: given up after {tries} tries in {waited:.1f} s, last try: {what}")
    else:
        log(f"relay: answered with HTTP {status} after {tries} tries in {waited:.1f} s")
    return status, data, content_type, tries


def make_server(target, port, deadline_s, pauses_s=PAUSES_S, log=print, per_try_s=PER_TRY_S,
                key=None):
    """The relay as a server object on 127.0.0.1:<port> (port 0 = any free
    port); the caller runs serve_forever(). With key, every request is sent
    with that key as its Authorization header, whatever the client sent."""
    target = target.rstrip("/")

    class Relay(BaseHTTPRequestHandler):
        def _relay(self, method):
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length else None
            headers = {name: self.headers[name] for name in FORWARDED_HEADERS if self.headers.get(name)}
            if key is not None:
                headers["Authorization"] = f"Bearer {key}"
            status, data, content_type, _ = send_until_answered(
                method, target + self.path, body, headers, deadline_s, pauses_s, log, per_try_s,
            )
            self.send_response(status)
            self.send_header("Content-Type", content_type or "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            self._relay("POST")

        def do_GET(self):
            self._relay("GET")

        def log_message(self, *_):
            # The default line would name the path of every request; the
            # relay's own lines say what matters.
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Relay)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--target", required=True, help="base address of the hosted server")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--deadline", type=float, default=100.0, help="seconds per incoming request")
    parser.add_argument("--per-try", type=float, default=PER_TRY_S,
                        help="seconds one try may stay without an answer before it is sent again")
    parser.add_argument("--ready", help="file (named pipe) that gets the line 'listening <port>'")
    parser.add_argument("--key-file", help="file with a line NAME=value; the value becomes the Authorization key")
    parser.add_argument("--key-name", default="GEMINI_API_KEY", help="the NAME in the key file")
    args = parser.parse_args()

    def log(line):
        print(line, flush=True)

    key = read_key(args.key_file, args.key_name) if args.key_file else None
    server = make_server(args.target, args.port, args.deadline, log=log, per_try_s=args.per_try, key=key)
    log(f"relay: listening on 127.0.0.1:{server.server_address[1]}, sending to {args.target}; "
        f"{args.per_try:g} s per try, {args.deadline:g} s per request")
    if args.ready:
        with open(args.ready, "w") as ready:
            ready.write(f"listening {server.server_address[1]}\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
