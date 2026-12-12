"""Tests of the demo's addresses in src/franka_capx_sam3/capx_client.py:
scene_state (GET /demo/scene), new_scene (POST /demo/new-scene) and
camera_url. The client talks here to a stand-in on this computer's own
address that answers what the test sets. That proves the client's side; that
scripts/capx_demo_server_in_ryzers.py answers this way is proved by the
notebook's live check, which asks the real server.

They prove:
- the scene's state comes back as the server gave it, and an answer without
  its two yes-or-no facts is an error;
- a new scene is asked for with a POST without content and counts only when
  the server answers "drawn";
- the server's refusal while a trial runs (status 409) is an error that
  carries the server's own words.

Run: python3 -m unittest discover -s workshops/Franka-CaP-X-SAM3/tests -v
"""

import json
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

WORKSHOP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSHOP / "src"))

from franka_capx_sam3.capx_client import CapxClient, CapxServerError  # noqa: E402

LIMIT_S = 10  # the bound of each request of these tests


class StandInServer:
    """Answers each request with (status, body) from ``answers`` by "METHOD path", and keeps
    what it was asked in ``asked``."""

    def __init__(self) -> None:
        self.answers: dict = {}
        self.asked: list = []
        stand_in = self

        class Handler(BaseHTTPRequestHandler):
            def answer(self) -> None:
                content = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                stand_in.asked.append((self.command, self.path, content))
                status, body = stand_in.answers.get(f"{self.command} {self.path}", (404, {"detail": "Not Found"}))
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            do_GET = do_POST = answer

            def log_message(self, format: str, *args) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


class TheDemoAddresses(unittest.TestCase):
    def setUp(self):
        self.server = StandInServer()
        self.addCleanup(self.server.close)
        self.client = CapxClient(self.server.url + "/")

    def test_the_scenes_state_is_the_servers_answer(self):
        state = {"scene_waits": True, "trial_runs": False, "frame": 80}
        self.server.answers["GET /demo/scene"] = (200, state)
        self.assertEqual(self.client.scene_state(LIMIT_S), state)
        self.assertEqual(self.server.asked, [("GET", "/demo/scene", b"")])

    def test_a_state_without_its_two_facts_is_an_error(self):
        for answer in ({"frame": 80}, {"scene_waits": "yes", "trial_runs": False}, {"scene_waits": True}):
            self.server.answers["GET /demo/scene"] = (200, answer)
            with self.assertRaises(CapxServerError):
                self.client.scene_state(LIMIT_S)

    def test_a_new_scene_is_a_post_without_content_and_counts_when_the_server_says_drawn(self):
        drawn = {"status": "drawn", "frame": 81, "seconds": 1.041}
        self.server.answers["POST /demo/new-scene"] = (200, drawn)
        self.assertEqual(self.client.new_scene(LIMIT_S), drawn)
        self.assertEqual(self.server.asked, [("POST", "/demo/new-scene", b"")])
        self.server.answers["POST /demo/new-scene"] = (200, {"status": "busy"})
        with self.assertRaises(CapxServerError):
            self.client.new_scene(LIMIT_S)

    def test_the_refusal_while_a_trial_runs_carries_the_servers_words(self):
        words = "a trial is running; a new scene can be drawn when it has ended"
        self.server.answers["POST /demo/new-scene"] = (409, {"detail": words})
        with self.assertRaises(CapxServerError) as refused:
            self.client.new_scene(LIMIT_S)
        self.assertIn("409", str(refused.exception))
        self.assertIn(words, str(refused.exception))

    def test_the_camera_address_is_the_servers_plus_the_demo_path(self):
        self.assertEqual(self.client.camera_url, self.server.url + "/demo/camera")


if __name__ == "__main__":
    unittest.main()
