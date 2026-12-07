"""Tests of scripts/picture_request_relay.py against a stand-in server on this
computer that refuses a set number of times. They prove the relay's own
logic: what it sends again (a refused request, and a request that got no
answer), what it hands back unchanged, and that it stops at its deadline. That the relay works with Google's server is proved by the
readiness check of gap_shipped_graph_in_ryzers.sh, which sends a real picture
request through it.

Run: python3 -m unittest discover -s workshops/franka-CaP-X-SAM3/tests -v
"""

import json
import sys
import threading
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import picture_request_relay as relay  # noqa: E402


SILENT = "silent"


class StandInServer:
    """Answers with the statuses of `plan` in order, then with 200. For the
    plan entry SILENT it takes the request and sends nothing until the test
    ends. It keeps what it received."""

    def __init__(self, plan):
        self.plan = list(plan)
        self.received = []
        self.test_ended = threading.Event()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def _answer(self):
                length = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(length) if length else b""
                outer.received.append({
                    "method": self.command,
                    "path": self.path,
                    "body": body,
                    "authorization": self.headers.get("Authorization"),
                    "content_type": self.headers.get("Content-Type"),
                    "other": self.headers.get("X-Not-Forwarded"),
                })
                status = outer.plan.pop(0) if outer.plan else 200
                if status == SILENT:
                    outer.test_ended.wait()
                    self.close_connection = True
                    return
                data = json.dumps({"status": status, "echo": body.decode()}).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            do_POST = _answer
            do_GET = _answer

            def log_message(self, *_):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.address = f"http://127.0.0.1:{self.server.server_address[1]}/base"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def close(self):
        self.test_ended.set()
        self.server.shutdown()
        self.server.server_close()


class RelayTest(unittest.TestCase):
    def start(self, plan, deadline_s=10.0, pauses_s=(0.01,), per_try_s=5.0, key=None):
        self.stand_in = StandInServer(plan)
        self.addCleanup(self.stand_in.close)
        self.lines = []
        server = relay.make_server(
            self.stand_in.address, 0, deadline_s, pauses_s, self.lines.append, per_try_s, key=key,
        )
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_address[1]}"

    def post(self, address, body=b'{"question": "A or B?"}'):
        request = urllib.request.Request(
            address + "/chat/completions", data=body, method="POST",
            headers={
                "Authorization": "Bearer test-key",
                "Content-Type": "application/json",
                "X-Not-Forwarded": "x",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as answer:
                return answer.status, json.loads(answer.read())
        except urllib.error.HTTPError as refusal:
            return refusal.code, json.loads(refusal.read())

    def test_an_answered_request_is_sent_once_and_handed_back_unchanged(self):
        address = self.start(plan=[])
        status, answer = self.post(address)
        self.assertEqual(status, 200)
        self.assertEqual(answer, {"status": 200, "echo": '{"question": "A or B?"}'})
        self.assertEqual(len(self.stand_in.received), 1)
        seen = self.stand_in.received[0]
        self.assertEqual(seen["path"], "/base/chat/completions")
        self.assertEqual(seen["authorization"], "Bearer test-key")
        self.assertEqual(seen["content_type"], "application/json")
        self.assertIsNone(seen["other"])

    def test_a_refused_request_is_sent_again_until_it_is_answered(self):
        address = self.start(plan=[503, 429, 503])
        status, answer = self.post(address)
        self.assertEqual(status, 200)
        self.assertEqual(answer["echo"], '{"question": "A or B?"}')
        self.assertEqual(len(self.stand_in.received), 4)
        self.assertEqual({seen["body"] for seen in self.stand_in.received}, {b'{"question": "A or B?"}'})
        self.assertIn("relay: answered with HTTP 200 after 4 tries", self.lines[-1])

    def test_an_answer_that_is_no_refusal_is_not_sent_again(self):
        address = self.start(plan=[400])
        status, answer = self.post(address)
        self.assertEqual(status, 400)
        self.assertEqual(answer["status"], 400)
        self.assertEqual(len(self.stand_in.received), 1)

    def test_it_gives_up_at_the_deadline_and_hands_back_the_refusal(self):
        address = self.start(plan=[503] * 1000, deadline_s=0.3, pauses_s=(0.05,))
        status, answer = self.post(address)
        self.assertEqual(status, 503)
        self.assertEqual(answer["status"], 503)
        self.assertGreater(len(self.stand_in.received), 1)
        self.assertIn("relay: given up after", self.lines[-1])

    def test_a_request_that_gets_no_answer_is_sent_again(self):
        # What Google did on 4 December 2026: it took the request and sent
        # nothing. The deadline is far away, so only the limit per try can
        # make the relay send the request again.
        address = self.start(plan=[SILENT, 503, SILENT], deadline_s=20.0, per_try_s=0.2)
        status, answer = self.post(address)
        self.assertEqual(status, 200)
        self.assertEqual(answer["echo"], '{"question": "A or B?"}')
        self.assertEqual(len(self.stand_in.received), 4)
        self.assertIn("relay: try 1: no answer within 0.2 s (TimeoutError), sent again", self.lines[0])
        self.assertIn("relay: try 2: refused with HTTP 503, sent again", self.lines[1])
        self.assertIn("relay: answered with HTTP 200 after 4 tries", self.lines[-1])

    def test_it_gives_up_at_the_deadline_when_no_try_is_answered(self):
        address = self.start(plan=[SILENT] * 1000, deadline_s=0.5, pauses_s=(0.01,), per_try_s=0.1)
        status, answer = self.post(address)
        self.assertEqual(status, 504)
        self.assertEqual(answer, {"error": {"message": "relay: no answer from the server"}})
        self.assertGreater(len(self.stand_in.received), 2)
        self.assertIn("relay: given up after", self.lines[-1])
        self.assertIn("last try: no answer within", self.lines[-1])

    def test_a_get_request_is_relayed_too(self):
        address = self.start(plan=[503])
        with urllib.request.urlopen(address + "/models", timeout=30) as answer:
            self.assertEqual(answer.status, 200)
        self.assertEqual([seen["method"] for seen in self.stand_in.received], ["GET", "GET"])
        self.assertEqual(self.stand_in.received[0]["path"], "/base/models")

    def test_no_line_of_the_log_holds_the_key_or_the_body(self):
        address = self.start(plan=[503])
        self.post(address)
        text = "\n".join(self.lines)
        self.assertNotIn("test-key", text)
        self.assertNotIn("A or B?", text)

    def test_with_a_key_the_relay_replaces_the_callers_authorization(self):
        # The client sends "test-key"; the relay must send the injected key
        # instead, and that key must not appear in the log.
        address = self.start(plan=[], key="injected-key")
        status, _ = self.post(address)
        self.assertEqual(status, 200)
        self.assertEqual(self.stand_in.received[0]["authorization"], "Bearer injected-key")
        self.assertNotIn("injected-key", "\n".join(self.lines))

    def test_without_a_key_the_callers_authorization_is_forwarded(self):
        address = self.start(plan=[])
        self.post(address)
        self.assertEqual(self.stand_in.received[0]["authorization"], "Bearer test-key")

    def test_read_key_finds_the_named_line_and_refuses_a_missing_one(self):
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "key"
            path.write_text("OTHER=x\nGEMINI_API_KEY=abc123\n")
            self.assertEqual(relay.read_key(str(path), "GEMINI_API_KEY"), "abc123")
            with self.assertRaises(ValueError):
                relay.read_key(str(path), "MISSING")


if __name__ == "__main__":
    unittest.main()
