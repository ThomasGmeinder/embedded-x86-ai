"""Client of CaP-X's web application (capx/web/server.py of
github.com/capgym/cap-x, commit 53e9966, as built into the image ryzerdocker
by AMD's Ryzers package capx). scripts/capx_demo_server.sh starts it at
http://127.0.0.1:8200, through scripts/capx_demo_server_in_ryzers.py, which
builds the demo's cube scene first and starts no 3D viewer.

What the server offers and this client uses:
- POST /api/start-trial starts one trial and answers with a session id;
- a WebSocket at /ws/<session id> sends what happens in the trial as events
  (JSON objects with "type", "timestamp" and "session_id"). On connecting the
  server first sends the events it has stored so far, so nothing is missed
  between the start request and the connection;
- POST /api/stop stops the trial of a session.

What scripts/capx_demo_server_in_ryzers.py adds to that server, and this
client uses for the live demo:
- GET /demo/scene says whether a drawn layout waits for a trial and whether a
  trial runs;
- POST /demo/new-scene draws a new layout (refused while a trial runs);
- GET /demo/camera is the simulation's camera as a stream of JPEG pictures
  (read by camera_stream.py; this client only names its address).

The server is the one authority for the trial: the trial has ended when the
server sends a "state_update" event whose state is complete, error or idle
(capx/web/async_trial_runner.py sends one on each of its ways out), and it
was stopped when the server answers the stop request with "stopped". This
client keeps no state of its own about the trial and never waits by time:
it awaits the next event, with one bound per event that fails when it passes.

Run as a program it starts one trial, writes every event to a file (pictures
as their sizes only) and prints when each stage began. The settings file
chooses the order of the two cubes; `scripts/capx_demo_server.sh status`
prints the path of the one for each order:

    PYTHONPATH=src python3 -m franka_capx_sam3.capx_client \\
        --config-path /ryzers/cap-x/outputs/run-logs/<run>-settings-red-on-green.yaml \\
        --events-file runs/<run>/trial-1-events.jsonl
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Any, AsyncIterator

import websockets

# The states with which the server says that a trial is over
# (capx/web/models.py, SessionState; capx/web/async_trial_runner.py).
TRIAL_ENDED_STATES = ("complete", "error", "idle")

# The settings of the measured batch runs of the kind gpt-oss-fixes and of the
# two demo kinds (scripts/capx_cubes_gemini_writer_in_ryzers.sh): the program writer and its
# address inside the container, 4096 tokens at most, temperature 1.0.
WRITER_MODEL = "gpt-oss-20b"
WRITER_URL = "http://127.0.0.1:8132/v1/chat/completions"
WRITER_MAX_TOKENS = 4096
WRITER_TEMPERATURE = 1.0

# The longest wait for the next event before the trial is reported as
# stalled. In the batch run of 12 December 2026 the longest wait between two
# files CaP-X wrote was 36.9 s, the program writer's answer
# (runs/capx-gpt-oss-fixes-solver-patch-20261212-111710/watch.log). Limit = 36.9 x 2.
EVENT_LIMIT_S = 74.0


class CapxServerError(RuntimeError):
    """The server refused a request, could not be reached, or closed the events early."""


class CapxEventTimeout(CapxServerError):
    """No event arrived within the bound for the next event."""


class CapxClient:
    """One client of one CaP-X web server. It holds the address and nothing else."""

    def __init__(self, base_url: str = "http://127.0.0.1:8200") -> None:
        self.base_url = base_url.rstrip("/")

    # ---- requests ---------------------------------------------------------------------

    def _post(self, path: str, body: dict[str, Any], limit_s: float) -> dict[str, Any]:
        return self._ask(urllib.request.Request(
            self.base_url + path,
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        ), path, limit_s)

    def _ask(self, request: urllib.request.Request, path: str, limit_s: float) -> dict[str, Any]:
        try:
            with urllib.request.urlopen(request, timeout=limit_s) as answer:
                return json.loads(answer.read().decode())
        except urllib.error.HTTPError as error:
            detail = error.read().decode(errors="replace")
            raise CapxServerError(f"{path} was refused with status {error.code}: {detail}") from error
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            raise CapxServerError(f"{path} got no answer from {self.base_url} within {limit_s} s: {error}") from error

    def start_trial(
        self,
        config_path: str,
        limit_s: float,
        model: str = WRITER_MODEL,
        server_url: str = WRITER_URL,
        max_tokens: int = WRITER_MAX_TOKENS,
        temperature: float = WRITER_TEMPERATURE,
    ) -> str:
        """Asks the server for one trial and returns the session id.

        config_path is the settings file's path as the server sees it (inside
        the container). No picture model is named: the measured settings ask none.
        """
        answer = self._post(
            "/api/start-trial",
            {
                "config_path": config_path,
                "model": model,
                "server_url": server_url,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "use_visual_feedback": None,
                "use_img_differencing": None,
                "visual_differencing_model": None,
                "visual_differencing_model_server_url": None,
            },
            limit_s,
        )
        session_id = answer.get("session_id")
        if not isinstance(session_id, str) or not session_id:
            raise CapxServerError(f"/api/start-trial answered without a session id: {answer}")
        return session_id

    def stop_trial(self, session_id: str, limit_s: float) -> None:
        """Stops the session's trial. Returns when the server has answered that it is stopped."""
        answer = self._post("/api/stop", {"session_id": session_id}, limit_s)
        if answer.get("status") != "stopped":
            raise CapxServerError(f"/api/stop did not answer 'stopped': {answer}")

    # ---- the demo's addresses (scripts/capx_demo_server_in_ryzers.py) ---------------------

    def scene_state(self, limit_s: float) -> dict[str, Any]:
        """The server's word on the scene: {"scene_waits": whether a drawn layout waits for a
        trial, "trial_runs": whether a trial runs, "frame": the newest camera frame's number}."""
        answer = self._ask(urllib.request.Request(self.base_url + "/demo/scene", method="GET"), "/demo/scene", limit_s)
        if not isinstance(answer.get("scene_waits"), bool) or not isinstance(answer.get("trial_runs"), bool):
            raise CapxServerError(f"/demo/scene answered without scene_waits and trial_runs: {answer}")
        return answer

    def new_scene(self, limit_s: float) -> dict[str, Any]:
        """Asks the server to draw a new layout of the two cubes. Returns its answer (with
        "seconds", the time the draw took) when it says "drawn"; the server refuses while a
        trial runs, and that refusal is raised with the server's own words."""
        answer = self._ask(urllib.request.Request(self.base_url + "/demo/new-scene", data=b"", method="POST"),
                           "/demo/new-scene", limit_s)
        if answer.get("status") != "drawn":
            raise CapxServerError(f"/demo/new-scene did not answer 'drawn': {answer}")
        return answer

    @property
    def camera_url(self) -> str:
        return self.base_url + "/demo/camera"

    # ---- events -----------------------------------------------------------------------

    def events_url(self, session_id: str) -> str:
        scheme, _, rest = self.base_url.partition("://")
        return f"{'wss' if scheme == 'https' else 'ws'}://{rest}/ws/{session_id}"

    async def events(self, session_id: str, event_limit_s: float = EVENT_LIMIT_S) -> AsyncIterator[dict[str, Any]]:
        """Yields the session's events as the server sends them, the stored ones first.

        It ends after the event with which the server says the trial is over.
        It raises CapxEventTimeout when the next event does not arrive within
        event_limit_s, and CapxServerError when the server closes the
        connection before it has said that the trial is over.
        """
        # max_size: an event can hold camera pictures. ping_interval: this
        # side sends no pings of its own; a connection it closed for a late
        # answer would make the server drop a finished session
        # (capx/web/session_manager.py, on_websocket_disconnect).
        async with websockets.connect(self.events_url(session_id), max_size=None, ping_interval=None) as socket:
            while True:
                try:
                    message = await asyncio.wait_for(socket.recv(), timeout=event_limit_s)
                except asyncio.TimeoutError as error:
                    raise CapxEventTimeout(f"no event from the server within {event_limit_s} s") from error
                except websockets.ConnectionClosed as error:
                    raise CapxServerError(
                        f"the server closed the events before it said the trial is over: {error}"
                    ) from error
                event = json.loads(message)
                yield event
                if trial_ended(event):
                    return


def trial_ended(event: dict[str, Any]) -> bool:
    """Whether this event is the server's word that the trial is over."""
    return event.get("type") == "state_update" and event.get("state") in TRIAL_ENDED_STATES


# ---- what a run of this file as a program writes and prints ---------------------------

def without_pictures(event: dict[str, Any]) -> dict[str, Any]:
    """The event with each picture replaced by its size, for a file a person reads."""
    slim = dict(event)
    if isinstance(slim.get("images"), list):
        slim["images"] = [{"base64_characters": len(picture)} for picture in slim["images"]]
    if isinstance(slim.get("image_base64"), str):
        slim["image_base64"] = {"base64_characters": len(slim["image_base64"])}
    return slim


def event_time(event: dict[str, Any]) -> datetime:
    """The server's own time stamp of the event (UTC, written with a trailing Z)."""
    return datetime.fromisoformat(event["timestamp"].replace("Z", "+00:00")).astimezone(timezone.utc)


def describe(event: dict[str, Any]) -> str:
    """One short phrase for what the event says, from the event's own fields."""
    kind = event.get("type", "?")
    if kind == "state_update":
        return f"state: {event.get('state')}"
    if kind == "environment_init":
        return f"environment: {event.get('status')}"
    if kind == "model_streaming_start":
        return f"the program writer starts ({event.get('model_name')})"
    if kind == "model_streaming_end":
        return f"the program is written ({len(event.get('content') or '')} characters, {len(event.get('code_blocks') or [])} code blocks)"
    if kind == "code_execution_start":
        return f"the program starts to run (block {event.get('block_index')})"
    if kind == "execution_step":
        return f"step {event.get('step_index')}: {event.get('tool_name')}, {len(event.get('images') or [])} pictures"
    if kind == "code_execution_result":
        return (f"the program has run (success {event.get('success')}, reward {event.get('reward')}, "
                f"task completed {event.get('task_completed')})")
    if kind == "trial_complete":
        return (f"the trial is complete (success {event.get('success')}, reward {event.get('total_reward')}, "
                f"task completed {event.get('task_completed')})")
    if kind == "error":
        return f"error: {event.get('message')}"
    return kind


def stage_report(events: list[dict[str, Any]]) -> list[str]:
    """The lines a run prints at its end: when each event came, counted in seconds
    from the first event by the server's own time stamps, and how many pieces of
    the program writer's answer came in between (they are counted, not listed)."""
    if not events:
        return ["no event was received"]
    begin = event_time(events[0])
    lines = []
    pieces = {"content_delta": 0, "reasoning_delta": 0}
    first_piece: dict[str, float] = {}
    for event in events:
        seconds = (event_time(event) - begin).total_seconds()
        if event.get("type") == "model_streaming_delta":
            for name in pieces:
                if event.get(name):
                    pieces[name] += 1
                    first_piece.setdefault(name, seconds)
            continue
        lines.append(f"{seconds:8.1f} s  {describe(event)}")
    for name, label in (("reasoning_delta", "thinking"), ("content_delta", "answer")):
        if pieces[name]:
            lines.append(f"pieces of the program writer's {label}: {pieces[name]}, the first at {first_piece[name]:.1f} s")
        else:
            lines.append(f"pieces of the program writer's {label}: none")
    return lines


async def run_trial(client: CapxClient, arguments: argparse.Namespace) -> int:
    loop = asyncio.get_running_loop()
    asked = datetime.now(timezone.utc)
    session_id = await loop.run_in_executor(
        None, lambda: client.start_trial(arguments.config_path, arguments.request_limit))
    print(f"trial asked for at {asked.isoformat()}, session {session_id}, "
          f"answered after {(datetime.now(timezone.utc) - asked).total_seconds():.3f} s", flush=True)
    events: list[dict[str, Any]] = []
    stopped = False
    with open(arguments.events_file, "w") as file:
        async for event in client.events(session_id, arguments.event_limit):
            received = datetime.now(timezone.utc).isoformat()
            file.write(json.dumps({"received": received, "event": without_pictures(event)}) + "\n")
            file.flush()
            events.append(event)
            if event.get("type") != "model_streaming_delta":
                print(f"event: {describe(event)}", flush=True)
            if arguments.stop_at and event.get("type") == arguments.stop_at:
                print(f"asking the server to stop the trial (at the first event {arguments.stop_at})", flush=True)
                await loop.run_in_executor(None, lambda: client.stop_trial(session_id, arguments.request_limit))
                print(f"the server answered 'stopped' after "
                      f"{(datetime.now(timezone.utc) - datetime.fromisoformat(received)).total_seconds():.1f} s", flush=True)
                stopped = True
                break
    print("---- when each event came, by the server's time stamps, from the first event ----")
    print(f"the first event came {(event_time(events[0]) - asked).total_seconds():.1f} s after the trial was asked for"
          if events else "no event")
    for line in stage_report(events):
        print(line)
    if stopped:
        print("RESULT: stopped on request")
        return 0
    last = events[-1]
    complete = [event for event in events if event.get("type") == "trial_complete"]
    if last.get("state") == "complete" and complete:
        done = bool(complete[-1].get("task_completed"))
        print(f"RESULT: the trial ran to its end, task completed: {done}, reward {complete[-1].get('total_reward')}")
        return 0 if done else 1
    print(f"RESULT: the trial ended in the state {last.get('state')} without a result")
    return 3


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Start one trial on CaP-X's web server and record its events.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8200")
    parser.add_argument("--config-path", required=True, help="the settings file's path inside the container")
    parser.add_argument("--events-file", required=True, help="where every event is written, one JSON object per line")
    parser.add_argument("--request-limit", type=float, required=True,
                        help="seconds a request to the server may take")
    parser.add_argument("--event-limit", type=float, default=EVENT_LIMIT_S,
                        help="seconds until the next event before the trial is reported as stalled")
    parser.add_argument("--stop-at", default="",
                        help="an event type; at its first event the server is asked to stop the trial")
    arguments = parser.parse_args(argv)
    try:
        return asyncio.run(run_trial(CapxClient(arguments.base_url), arguments))
    except CapxEventTimeout as error:
        print(f"STALLED: {error}")
        return 4
    except CapxServerError as error:
        print(f"FAILED: {error}")
        return 3


if __name__ == "__main__":
    sys.exit(main())
