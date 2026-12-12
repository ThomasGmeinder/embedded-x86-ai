"""Tests of src/franka_capx_sam3/capx_client.py, the client of CaP-X's web
server. This computer has no CaP-X outside the container, so the client talks
here to a stand-in server on this computer's own address that answers the two
requests and sends events over a WebSocket on one port, as CaP-X's server
does. That proves the client's side only: what it sends, and what it does
with what comes back. That CaP-X's real server answers this way is proved by
the trials run through it (README, "Live demo").

They prove:
- a trial is asked for with the settings of the measured batch runs and no
  picture model, and the session id of the answer is returned;
- a refusal of the server, and a server that is not there, are errors that
  carry the server's own words;
- the events come out in the order sent and end with the server's word that
  the trial is over (complete, error or idle), also when the server keeps
  the connection open and sends more;
- a server that closes the connection before that word, and a server that
  falls silent, are errors of their own kinds (no retry);
- a stop is asked for the session and counts only when the server answers
  "stopped";
- run as a program: every event is written to the file with pictures as
  their sizes, the stages are printed from the server's time stamps, and the
  exit status says whether the task was completed; with --stop-at the server
  is asked to stop at the first event of that type.

Run: python3 -m unittest discover -s workshops/Franka-CaP-X-SAM3/tests -v
"""

import asyncio
import contextlib
import io
import json
import os
import shutil
import socket
import sys
import tempfile
import threading
import unittest
from pathlib import Path

import tornado.httpserver
import tornado.netutil
import tornado.web
import tornado.websocket

WORKSHOP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSHOP / "src"))

from franka_capx_sam3 import capx_client  # noqa: E402
from franka_capx_sam3.capx_client import CapxClient, CapxEventTimeout, CapxServerError  # noqa: E402

SESSION = "0d5c2c0e-stand-in"


def event(kind, second, **fields):
    """An event as CaP-X's server writes it: type, UTC time stamp with Z, session id."""
    return {"type": kind, "timestamp": f"2026-12-12T10:17:{second:06.3f}Z", "session_id": SESSION, **fields}


TRIAL = [
    event("state_update", 0.0, state="running"),
    event("environment_init", 0.5, status="starting"),
    event("environment_init", 3.0, status="complete"),
    event("model_streaming_start", 3.5, phase="initial", model_name="gpt-oss-20b"),
    event("model_streaming_delta", 4.0, reasoning_delta="The red cube"),
    event("model_streaming_delta", 9.0, content_delta="import numpy"),
    event("model_streaming_delta", 9.5, content_delta=" as np"),
    event("model_streaming_end", 20.0, content="import numpy as np", code_blocks=["import numpy as np"], decision="initial"),
    event("code_execution_start", 20.5, block_index=0, code="import numpy as np"),
    event("execution_step", 22.0, block_index=0, step_index=0, tool_name="SAM3 Segmentation", text="red cube",
          images=["QUJD" * 100, "REVG" * 50]),
    event("code_execution_result", 40.0, block_index=0, success=True, stdout="", stderr="", reward=1.0, task_completed=True),
    event("trial_complete", 41.0, success=True, total_reward=1.0, task_completed=True, num_regenerations=0,
          num_code_blocks=1, summary="ok"),
    event("state_update", 41.5, state="complete"),
]


class StandInServer:
    """Answers /api/start-trial and /api/stop and sends `events` to whoever connects to /ws/<session>."""

    def __init__(self, events, refuse_start=False, refuse_stop=False, close_after_events=False):
        self.events = events
        self.refuse_start = refuse_start
        self.refuse_stop = refuse_stop
        self.close_after_events = close_after_events
        self.requests = []  # (path, body) of every request, in order
        self.connected_sessions = []
        stand_in = self

        class Start(tornado.web.RequestHandler):
            def post(self):
                body = json.loads(self.request.body)
                stand_in.requests.append(("/api/start-trial", body))
                if stand_in.refuse_start:
                    self.set_status(404)
                    self.write({"detail": f"Config file not found: {body['config_path']}"})
                else:
                    self.write({"session_id": SESSION, "status": "started"})

        class Stop(tornado.web.RequestHandler):
            def post(self):
                body = json.loads(self.request.body)
                stand_in.requests.append(("/api/stop", body))
                if stand_in.refuse_stop:
                    self.set_status(404)
                    self.write({"detail": "Session not found or not running"})
                else:
                    self.write({"status": "stopped"})

        class Events(tornado.websocket.WebSocketHandler):
            def open(self, session_id):
                stand_in.connected_sessions.append(session_id)
                for sent in stand_in.events:
                    self.write_message(json.dumps(sent))
                if stand_in.close_after_events:
                    self.close(4001, "Session replaced")

        self.application = tornado.web.Application(
            [(r"/api/start-trial", Start), (r"/api/stop", Stop), (r"/ws/(.*)", Events)])
        # Bound here, before the thread starts: the address is known at once, and
        # a connection made before the thread serves waits in the socket's queue.
        self.sockets = tornado.netutil.bind_sockets(0, "127.0.0.1", family=socket.AF_INET)
        self.url = f"http://127.0.0.1:{self.sockets[0].getsockname()[1]}"
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()

    def _serve(self):
        asyncio.set_event_loop(self.loop)
        server = tornado.httpserver.HTTPServer(self.application)
        server.add_sockets(self.sockets)
        self.loop.run_forever()
        server.stop()

    def close(self):
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join()


class WithStandIn(unittest.TestCase):
    def serve(self, events, **options):
        server = StandInServer(events, **options)
        self.addCleanup(server.close)
        return server

    def received(self, server, limit=5.0):
        async def collect():
            return [got async for got in CapxClient(server.url).events(SESSION, limit)]
        return asyncio.run(collect())


class RequestsTest(WithStandIn):
    def test_a_trial_is_asked_for_with_the_measured_settings_and_no_picture_model(self):
        server = self.serve([])
        session = CapxClient(server.url).start_trial("/ryzers/cap-x/outputs/run-logs/demo-settings.yaml", 5.0)
        self.assertEqual(session, SESSION)
        self.assertEqual(server.requests, [("/api/start-trial", {
            "config_path": "/ryzers/cap-x/outputs/run-logs/demo-settings.yaml",
            "model": "gpt-oss-20b",
            "server_url": "http://127.0.0.1:8132/v1/chat/completions",
            "max_tokens": 4096,
            "temperature": 1.0,
            "use_visual_feedback": None,
            "use_img_differencing": None,
            "visual_differencing_model": None,
            "visual_differencing_model_server_url": None,
        })])

    def test_a_refused_trial_is_an_error_with_the_servers_words(self):
        server = self.serve([], refuse_start=True)
        with self.assertRaises(CapxServerError) as raised:
            CapxClient(server.url).start_trial("/nowhere.yaml", 5.0)
        self.assertIn("404", str(raised.exception))
        self.assertIn("Config file not found: /nowhere.yaml", str(raised.exception))

    def test_a_server_that_is_not_there_is_an_error(self):
        with socket.socket() as unused:
            unused.bind(("127.0.0.1", 0))
            port = unused.getsockname()[1]
        with self.assertRaises(CapxServerError) as raised:
            CapxClient(f"http://127.0.0.1:{port}").start_trial("/any.yaml", 5.0)
        self.assertIn("/api/start-trial got no answer", str(raised.exception))

    def test_a_stop_names_the_session_and_counts_only_when_the_server_says_stopped(self):
        server = self.serve([])
        CapxClient(server.url).stop_trial(SESSION, 5.0)
        self.assertEqual(server.requests, [("/api/stop", {"session_id": SESSION})])
        refusing = self.serve([], refuse_stop=True)
        with self.assertRaises(CapxServerError) as raised:
            CapxClient(refusing.url).stop_trial(SESSION, 5.0)
        self.assertIn("Session not found or not running", str(raised.exception))

    def test_the_address_of_the_events_is_made_from_the_servers_address(self):
        self.assertEqual(CapxClient("http://127.0.0.1:8200/").events_url("abc"), "ws://127.0.0.1:8200/ws/abc")
        self.assertEqual(CapxClient("https://demo.example").events_url("abc"), "wss://demo.example/ws/abc")


class EventsTest(WithStandIn):
    def test_events_come_in_the_order_sent_and_end_with_the_servers_word_that_the_trial_is_over(self):
        # The server keeps the connection open and sends one more event after its word.
        late = event("state_update", 50.0, state="running")
        server = self.serve(TRIAL + [late])
        self.assertEqual(self.received(server), TRIAL)
        self.assertEqual(server.connected_sessions, [SESSION])

    def test_each_of_the_three_end_states_ends_the_events_and_no_other_state_does(self):
        for state in ("complete", "error", "idle"):
            self.assertTrue(capx_client.trial_ended(event("state_update", 1.0, state=state)), state)
            server = self.serve([event("state_update", 0.0, state="running"), event("state_update", 1.0, state=state),
                                 event("environment_init", 2.0, status="starting")])
            self.assertEqual([got.get("state") for got in self.received(server)], ["running", state])
        for state in ("running", "loading_config", "awaiting_user_input"):
            self.assertFalse(capx_client.trial_ended(event("state_update", 1.0, state=state)), state)
        # A result is not the end: the state after it is.
        self.assertFalse(capx_client.trial_ended(TRIAL[-2]))

    def test_a_server_that_closes_before_its_word_is_an_error(self):
        server = self.serve(TRIAL[:5], close_after_events=True)
        with self.assertRaises(CapxServerError) as raised:
            self.received(server)
        self.assertNotIsInstance(raised.exception, CapxEventTimeout)
        self.assertIn("closed the events before it said the trial is over", str(raised.exception))

    def test_a_server_that_falls_silent_is_reported_as_stalled_without_a_second_try(self):
        server = self.serve(TRIAL[:5])
        with self.assertRaises(CapxEventTimeout) as raised:
            self.received(server, limit=0.2)
        self.assertIn("no event from the server within 0.2 s", str(raised.exception))
        self.assertEqual(server.connected_sessions, [SESSION])  # connected once


class ReportTest(unittest.TestCase):
    def test_pictures_are_replaced_by_their_sizes_and_the_event_itself_is_left_alone(self):
        step = TRIAL[9]
        slim = capx_client.without_pictures(step)
        self.assertEqual(slim["images"], [{"base64_characters": 400}, {"base64_characters": 200}])
        self.assertEqual(slim["tool_name"], "SAM3 Segmentation")
        self.assertEqual(len(step["images"][0]), 400)
        feedback = event("visual_feedback", 1.0, image_base64="QUJD" * 10)
        self.assertEqual(capx_client.without_pictures(feedback)["image_base64"], {"base64_characters": 40})
        self.assertEqual(capx_client.without_pictures(TRIAL[0]), TRIAL[0])

    def test_the_stages_are_counted_from_the_first_event_by_the_servers_time_stamps(self):
        lines = capx_client.stage_report(TRIAL)
        self.assertEqual(lines, [
            "     0.0 s  state: running",
            "     0.5 s  environment: starting",
            "     3.0 s  environment: complete",
            "     3.5 s  the program writer starts (gpt-oss-20b)",
            "    20.0 s  the program is written (18 characters, 1 code blocks)",
            "    20.5 s  the program starts to run (block 0)",
            "    22.0 s  step 0: SAM3 Segmentation, 2 pictures",
            "    40.0 s  the program has run (success True, reward 1.0, task completed True)",
            "    41.0 s  the trial is complete (success True, reward 1.0, task completed True)",
            "    41.5 s  state: complete",
            "pieces of the program writer's thinking: 1, the first at 4.0 s",
            "pieces of the program writer's answer: 2, the first at 9.0 s",
        ])

    def test_a_writer_that_sends_no_pieces_and_a_trial_without_events_are_said_so(self):
        quiet = [sent for sent in TRIAL if sent["type"] != "model_streaming_delta"]
        self.assertEqual(capx_client.stage_report(quiet)[-2:], [
            "pieces of the program writer's thinking: none",
            "pieces of the program writer's answer: none",
        ])
        self.assertEqual(capx_client.stage_report([]), ["no event was received"])


class ProgramTest(WithStandIn):
    def run_program(self, server, *more):
        folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, folder, True)
        events_file = os.path.join(folder, "events.jsonl")
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            status = capx_client.main(["--base-url", server.url, "--config-path", "/in/container.yaml",
                                       "--events-file", events_file, "--request-limit", "5", "--event-limit", "5", *more])
        written = [json.loads(line) for line in Path(events_file).read_text().splitlines()] if os.path.exists(events_file) else []
        return status, output.getvalue(), written

    def test_a_trial_that_completes_the_task_is_written_whole_and_ends_with_status_0(self):
        server = self.serve(TRIAL)
        status, printed, written = self.run_program(server)
        self.assertEqual(status, 0)
        self.assertEqual([line["event"]["type"] for line in written], [sent["type"] for sent in TRIAL])
        self.assertEqual(written[9]["event"]["images"], [{"base64_characters": 400}, {"base64_characters": 200}])
        self.assertTrue(all("received" in line for line in written))
        self.assertIn("    41.0 s  the trial is complete (success True, reward 1.0, task completed True)", printed)
        self.assertIn("RESULT: the trial ran to its end, task completed: True, reward 1.0", printed)
        self.assertEqual(server.requests[0][1]["config_path"], "/in/container.yaml")

    def test_a_trial_that_does_not_complete_the_task_ends_with_status_1(self):
        failed = [dict(sent) for sent in TRIAL]
        failed[11].update(success=False, total_reward=0.0, task_completed=False)
        status, printed, _ = self.run_program(self.serve(failed))
        self.assertEqual(status, 1)
        self.assertIn("RESULT: the trial ran to its end, task completed: False, reward 0.0", printed)

    def test_a_trial_that_ends_in_an_error_ends_with_status_3(self):
        broken = TRIAL[:4] + [event("error", 5.0, message="the writer did not answer", recoverable=True),
                              event("state_update", 5.1, state="error")]
        status, printed, _ = self.run_program(self.serve(broken))
        self.assertEqual(status, 3)
        self.assertIn("error: the writer did not answer", printed)
        self.assertIn("RESULT: the trial ended in the state error without a result", printed)

    def test_with_stop_at_the_server_is_asked_to_stop_at_the_first_event_of_that_type(self):
        server = self.serve(TRIAL)
        status, printed, written = self.run_program(server, "--stop-at", "code_execution_start")
        self.assertEqual(status, 0)
        self.assertEqual([path for path, _ in server.requests], ["/api/start-trial", "/api/stop"])
        self.assertEqual(server.requests[1][1], {"session_id": SESSION})
        self.assertEqual(written[-1]["event"]["type"], "code_execution_start")
        self.assertIn("RESULT: stopped on request", printed)

    def test_a_refused_trial_and_a_silent_server_end_with_statuses_of_their_own(self):
        status, printed, _ = self.run_program(self.serve([], refuse_start=True))
        self.assertEqual(status, 3)
        self.assertIn("FAILED: /api/start-trial was refused with status 404", printed)
        status, printed, _ = self.run_program(self.serve(TRIAL[:3]), "--event-limit", "0.2")
        self.assertEqual(status, 4)
        self.assertIn("STALLED: no event from the server within 0.2 s", printed)


if __name__ == "__main__":
    unittest.main()
