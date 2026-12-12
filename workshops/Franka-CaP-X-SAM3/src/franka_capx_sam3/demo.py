"""The live demo's session: the scene first, then a command, then one trial at a time.

``DemoSession`` owns the state the picture is drawn from: an immutable
:class:`demo_console.Snapshot` replaced whole, the transcript, the voice level
and one ``changed`` event the renderer blocks on. It keeps none of the
simulation's or the trial's state itself; it asks the demo's server
(scripts/capx_demo_server.sh; client: capx_client.py), which is the one
authority for each:

- whether a drawn layout waits for a trial and whether a trial runs: the
  server's /demo/scene, asked when a command arrives. (It has to be asked:
  CaP-X ends a running trial when a second one is started,
  capx/web/session_manager.py:159-164 of github.com/capgym/cap-x at 53e9966.)
- what happens in a trial: CaP-X's events, in the order the server sends them.
  The stages of the picture are set by them: the program writer starts, its
  text arrives piece by piece, the program starts to run, each step the
  program logs (among them the SAM 3 calls with their pictures), the result.
- which cube goes on which: the settings file of that order, which the trial
  request names (``scripts/capx_demo_server.sh status`` prints both paths).

The order of things, as the user sees it: the layout is there before anything
is asked. A stack command starts one trial on that layout. While it runs,
every other command but "stop" is refused, with a line in the transcript;
nothing is queued. When it has ended, its result stays in view, and the next
stack command is refused until "new scene" has drawn a new layout (the cubes
are where the trial left them). "new scene" may also be said before any
command. A stack command that does not say which cube the other one goes on
is refused.

One worker thread runs the requests (a trial, a new scene); it blocks on a
condition and follows a trial by blocking on the event stream. "stop" does not
wait for the worker: it asks the server on a thread of its own, and the
trial's events then end with the server's word that it stopped. A typed
sentence is given to Gemma on the caller's thread (the page's request), so
"stop" can be typed while a trial runs. Nothing here sleeps or polls.

``DemoStack`` starts the real parts around a session (the demo's server,
Gemma on the NPU through FastFlowLM, the camera reader, the microphone) and
stops them.

After the reference's demo.py (workshop SO-101_SmolVLA_SAM3, commit a155311):
the session with its snapshot, events and one worker, and the stack. The
rules above and everything about CaP-X are this demo's.
"""

from __future__ import annotations

import asyncio
import atexit
import base64
import io
import logging
import re
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable

from PIL import Image

from franka_capx_sam3.capx_client import EVENT_LIMIT_S, CapxClient, CapxServerError
from franka_capx_sam3.demo_console import (
    CHECK,
    COMMAND,
    COMPLETE,
    ERROR,
    PROGRAM,
    ROBOT,
    SCENE,
    STAGES,
    STOPPED_RUN,
    Snapshot,
    Step,
    VoiceLevel,
)
from franka_capx_sam3.voice import commands

logger = logging.getLogger(__name__)

WORKSHOP = Path(__file__).resolve().parents[2]
SERVER_SCRIPT = WORKSHOP / "scripts" / "capx_demo_server.sh"
TRANSCRIPT_LINES = 40
THINKING_KEPT = 600  # characters of the program writer's thinking that are kept for the picture
# The bound for one answer of the demo's server to a request (the scene's state, a new scene, a
# trial's start, a stop). The trial jobs of 12 December 2026 give every request the client's
# bound for the next event (runs/demo-20261212-130216/trial-job.sh: "--request-limit 74"); the
# answers themselves took 0.17 s at most for a trial's start and 1.09 s at most for a new scene
# (runs/demo-20261212-114607/trial-3.log; runs/perception-check-2/start.log).
REQUEST_LIMIT_S = EVENT_LIMIT_S
READY = 'the scene is ready: say or type which cube goes on which, for example "put the green cube on the red cube"'
NEXT = 'say "new scene" for a new layout'
# The lines `scripts/capx_demo_server.sh status` prints: the run, and per order the settings file.
RUN_LINE = re.compile(r"^up: tmux session \S+, run (\S+),", re.M)
SETTINGS_LINE = re.compile(
    r"^settings file for a (red on green|green on red) trial request \(its path in the container\): (\S+)$", re.M)


# The exit status of `scripts/capx_demo_server.sh status` while the container runs and its web
# server does not listen yet (the script's "starting").
STATUS_STARTING = 7


class SetupFailure(RuntimeError):
    """What must be put right before the demo can start; never a result of the demo."""


class StopFailure(RuntimeError):
    """A part of the demo did not stop as asked; the text says what was stopped and what was not."""


def settings_files(status_text: str) -> dict[str, str]:
    """{"red-on-green": path, "green-on-red": path} from the status command's lines."""
    return {words.replace(" ", "-"): path for words, path in SETTINGS_LINE.findall(status_text)}


def order_name(cube: str, on: str) -> str:
    """The name the server's script has for an order: "red-on-green", "green-on-red"."""
    return f"{cube}-on-{on}"


# What a SAM 3 step says first: "... segmentation for '<what was asked for>' ..." (written by
# _noted_best_mask in scripts/capx_franka_api_with_fixes.py, with CaP-X's own words).
ASKED_FOR = re.compile(r"for '([^']+)'")


def picture_caption(step: Step) -> str:
    """What the picture of a step is, in one line: the step's number and, for a SAM 3 step whose
    first line names what was asked for, that name. For any other step with a picture: the
    function and the first line it logged."""
    lines = [line.strip() for line in step.text.replace("**", "").splitlines() if line.strip()]
    asked = ASKED_FOR.search(lines[0]) if lines and step.tool.startswith("SAM3") else None
    if asked:
        return f"step {step.index}: SAM 3 looked for '{asked.group(1)}'"
    return f"step {step.index}, {step.tool}" + (f": {lines[0]}" if lines else "")


@dataclass(frozen=True)
class TrialRequest:
    cube: str  # the cube that is moved
    on: str  # the cube it is put on
    seconds: float  # Gemma's time for the command

    def __str__(self) -> str:
        return f"the trial {self.cube} on {self.on}"


@dataclass(frozen=True)
class SceneRequest:
    def __str__(self) -> str:
        return "a new scene"


class DemoSession:
    """The state of the demo and the one worker that asks the server for trials and scenes."""

    def __init__(self, client: CapxClient, settings: dict[str, str], ask: Callable[[str], tuple], *,
                 request_limit_s: float = REQUEST_LIMIT_S, event_limit_s: float = EVENT_LIMIT_S) -> None:
        self.client = client
        self.settings = dict(settings)  # order's name -> its settings file's path in the container
        self.ask = ask  # a typed sentence to Gemma's call (command, cube, on)
        self.request_limit_s = request_limit_s
        self.event_limit_s = event_limit_s
        self.camera = None  # camera_stream.CameraStream; set by whoever builds the session
        self.snapshot = Snapshot(status="starting")
        self.voice = VoiceLevel()
        self._transcript: deque = deque(maxlen=TRANSCRIPT_LINES)
        self._lines = threading.Lock()
        self.changed = threading.Event()  # something to draw
        # A command was received: the renderer draws now, not at its next frame.
        self.urgent = threading.Event()
        self.idle = threading.Event()  # no request runs and none waits
        self.results: list[dict] = []  # one entry per trial that was started, when it has ended
        # Where the picture is served and who draws it (demo_page.DemoPage, demo_view.DemoView): one
        # of each per session, as in the reference. Closed with the session.
        self.page = None
        self.view = None
        # Notified at every change of the snapshot: what ``wait_until`` waits on.
        self._progress = threading.Condition()
        # One request runs; while one runs or waits to be taken, another is refused.
        self._state = threading.Condition()
        self._current = None
        self._pending = None
        self._stopping = False
        self._trial: str | None = None  # the session id of the trial the server has not called over
        self._picture_source: str | None = None  # the picture last decoded, as the event carried it
        self._pictures = 0
        self._failure = ""
        self._worker = threading.Thread(target=self._serve, daemon=True, name="demo-trials")

    # -- what the picture reads ------------------------------------------------

    @property
    def transcript(self) -> tuple:
        with self._lines:
            return tuple(self._transcript)

    def say(self, text: str, kind: str = "note") -> None:
        logger.info("%s: %s", kind, text)
        with self._lines:
            self._transcript.append((text, kind))
        self.changed.set()

    def _emit(self, text: str, kind: str) -> None:
        """A line of a command: the picture is drawn for it at once."""
        self.say(text, kind)
        self.urgent.set()
        self.changed.set()

    def _set(self, snapshot: Snapshot) -> None:
        with self._progress:
            self.snapshot = snapshot
            self._progress.notify_all()
        self.changed.set()

    def _update(self, **fields) -> None:
        self._set(replace(self.snapshot, **fields))

    def wait_until(self, holds: Callable[[Snapshot], bool], timeout_s: float) -> bool:
        """One bounded wait until ``holds(snapshot)`` is true; False when the bound passed first."""
        with self._progress:
            return self._progress.wait_for(lambda: holds(self.snapshot), timeout_s)

    def wait_idle(self, timeout_s: float) -> bool:
        """One bounded wait until no request runs or waits."""
        return self.idle.wait(timeout_s)

    # -- the microphone's callbacks (the listener's thread) --------------------------

    def on_level(self, dbfs: float, speaking: bool) -> None:
        level = max(0.0, min(1.0, (dbfs + 60.0) / 60.0))
        self.voice = VoiceLevel(available=True, level=level, speaking=speaking, time=time.monotonic())
        self.changed.set()

    def microphone_failed(self, error: str) -> None:
        self.voice = VoiceLevel(available=False, error=error)
        self.say("no microphone: type a command", "error")

    def voice_event(self, kind: str, **values) -> None:
        """The listener's events in the place of its JSON lines. A stack command whose sentence
        was cut is said to be waiting; everything else that matters arrives as a command."""
        logger.info("voice %s: %s", kind, values)
        if kind == "early" and values.get("delivery") == "waiting":
            call = (values.get("command", ""), values.get("object", ""), values.get("place", ""))
            self.say(f"heard so far: {commands.readable(call)}; waiting for the rest of the sentence", "note")

    def command_received(self, decision) -> None:
        """A spoken command, the moment Gemma has written it (gemma_robot_voice.Decision). Called
        on the listener's thread: it must not block, and it does not."""
        self._received(decision.call, decision.inference_s)

    # -- commands (any thread) --------------------------------------------------------

    def submit(self, sentence: str) -> None:
        """A typed sentence. Gemma is asked on this thread; the command then takes the same way
        as a spoken one."""
        sentence = sentence.strip()
        if not sentence:
            return
        self._emit(f"you: {sentence}", "you")
        began = time.perf_counter()
        try:
            call = self.ask(sentence)
        except Exception as error:  # Gemma's server did not answer: nothing is started
            self.say(f"Gemma did not answer ({error}); nothing was started", "error")
            return
        self._received(call, time.perf_counter() - began)

    def _received(self, call: tuple, seconds: float) -> None:
        command, cube, on = call
        if command == commands.UNKNOWN:
            self._emit(f"-> no command  ({seconds:.2f} s)", "call")
            return
        self._emit(f"-> {commands.readable(call)}  ({seconds:.2f} s)", "call")
        if command == commands.SIMPLE["stop"]:
            self.stop()
        elif command == commands.SIMPLE["new"]:
            self._request(SceneRequest())
        elif command != commands.STACK:
            self.say(f"refused: the demo has no command {command!r}", "error")
        elif not commands.complete(call):
            self.say(f"refused: say which cube the {cube} cube goes on; nothing moves", "error")
        else:
            self._request(TrialRequest(cube, on, seconds))

    def new_scene(self) -> None:
        """The page's "new scene" button."""
        self._emit("you: new scene (button)", "you")
        self._request(SceneRequest())

    def stop(self) -> None:
        """Asks the server to stop the running trial, on a thread of its own: the caller may be
        the listener, which must not wait, and the worker is busy following the trial."""
        threading.Thread(target=self._stop_now, daemon=True, name="demo-stop").start()

    def _stop_now(self) -> None:
        with self._state:
            trial = self._trial
        if trial is None:
            self.say("stop: no trial is running", "note")
            return
        try:
            self.client.stop_trial(trial, self.request_limit_s)
        except CapxServerError as error:
            self.say(f"stop: {error}", "error")
        else:
            self.say("stop: the server has stopped the trial", "note")

    def _request(self, request) -> bool:
        with self._state:
            busy = self._current if self._current is not None else self._pending
            if busy is None and not self._stopping:
                self._pending = request
                self.idle.clear()
                self._state.notify_all()
        if busy is not None:
            self.say(f'refused: {busy} is under way; say "stop", or wait until it has ended', "error")
        return busy is None

    # -- start and end -------------------------------------------------------------

    def start(self) -> "DemoSession":
        """Shows the scene as the server has it. A server whose layout was used by an earlier
        trial is asked for a new one, so that a layout waits before the first command."""
        state = self.client.scene_state(self.request_limit_s)
        if state["trial_runs"]:
            self._set(Snapshot(status="a trial that this session did not start runs on the server; "
                                      "commands are refused until it has ended",
                               stage=COMMAND, began=time.monotonic(), took=((SCENE, None),)))
        elif state["scene_waits"]:
            self._show_fresh_scene(None)
        else:
            self._show_fresh_scene(self.client.new_scene(self.request_limit_s).get("seconds"))
        self.idle.set()
        self._worker.start()
        return self

    def close(self) -> None:
        """Stops a running trial, ends the worker and closes the page."""
        with self._state:
            trial = self._trial
            self._stopping = True
            self._state.notify_all()
        if trial is not None:
            try:
                self.client.stop_trial(trial, self.request_limit_s)
            except CapxServerError as error:
                logger.warning("closing: the trial could not be stopped: %s", error)
        if self._worker.is_alive():
            # The worker follows the trial's events; after the stop the next one is the server's
            # word that the trial is over.
            self._worker.join(timeout=self.event_limit_s)
        if self.page is not None:
            self.page.close()  # after the view's last picture: the streams end on it

    # -- the worker ------------------------------------------------------------------

    def _serve(self) -> None:
        while True:
            with self._state:
                # Blocks until a request waits or the session closes.
                self._state.wait_for(lambda: self._pending is not None or self._stopping)
                if self._stopping:
                    return
                request, self._pending = self._pending, None
                self._current = request
            try:
                if isinstance(request, SceneRequest):
                    self._run_scene()
                else:
                    self._run_trial(request)
            except Exception as error:  # the picture tells; the worker lives on
                logger.exception("%s failed", request)
                self.say(f"{request} failed: {error}", "error")
            with self._state:
                self._current = None
                if self._pending is None:
                    self.idle.set()

    def _show_fresh_scene(self, seconds: float | None) -> None:
        self._set(Snapshot(status=READY, stage=COMMAND, began=time.monotonic(), took=((SCENE, seconds),)))

    def _run_scene(self) -> None:
        try:
            answer = self.client.new_scene(self.request_limit_s)
        except CapxServerError as error:
            self.say(f"refused by the server: {error}", "error")
            return
        self.say(f"new scene: the cubes are laid out anew ({answer.get('seconds', 0):.1f} s)", "note")
        self._show_fresh_scene(answer.get("seconds"))

    def _run_trial(self, request: TrialRequest) -> None:
        order = order_name(request.cube, request.on)
        if order not in self.settings:
            self.say(f"refused: the server has no settings file for {request.cube} on {request.on}", "error")
            return
        state = self.client.scene_state(self.request_limit_s)
        if state["trial_runs"]:
            self.say('refused: a trial is running on the server; it must end first', "error")
            return
        if not state["scene_waits"]:
            self.say(f"refused: the cubes lie where the last trial left them; {NEXT} first", "error")
            return
        self._picture_source, self._pictures, self._failure = None, 0, ""
        scene_took = dict(self.snapshot.took).get(SCENE)
        self._set(Snapshot(
            status=f"the trial starts: the {request.cube} cube goes on the {request.on} cube",
            stage=PROGRAM, began=time.monotonic(), order=(request.cube, request.on),
            took=((SCENE, scene_took), (COMMAND, request.seconds)),
        ))
        self.say(f"starting the trial: {request.cube} on {request.on}", "note")
        session_id = self.client.start_trial(self.settings[order], self.request_limit_s)
        with self._state:
            self._trial = session_id
        # Blocks on the trial's events until the server says that the trial is over. When that
        # word does not come (an error is raised here), the trial stays the one "stop" addresses.
        asyncio.run(self._follow(session_id))
        with self._state:
            self._trial = None
        snapshot = self.snapshot
        self.results.append({
            "order": order, "over": snapshot.over, "stacked": snapshot.stacked, "reward": snapshot.reward,
            "steps": len(snapshot.steps), "pictures": self._pictures, "program_characters": len(snapshot.program),
            "stage_seconds": dict(snapshot.took),
        })

    async def _follow(self, session_id: str) -> None:
        async for event in self.client.events(session_id, self.event_limit_s):
            self._on_event(event)

    # -- CaP-X's events (the worker's thread) -----------------------------------------

    def _enter(self, stage: str, **fields) -> None:
        """The stage that begins now. The stage before it is finished with its seconds; a stage
        entered again (a program written a second time) takes its later stages back."""
        snapshot, now = self.snapshot, time.monotonic()
        if snapshot.stage == stage:
            self._update(**fields)
            return
        took = tuple(item for item in snapshot.took if STAGES.index(item[0]) < STAGES.index(stage))
        if STAGES.index(snapshot.stage) < STAGES.index(stage):
            took += ((snapshot.stage, now - snapshot.began),)
        self._update(stage=stage, began=now, took=took, **fields)

    def _finish(self, over: str, **fields) -> None:
        snapshot = self.snapshot
        if snapshot.over:
            return  # the run's end was shown already
        took = snapshot.took
        if over == COMPLETE:
            took += ((snapshot.stage, time.monotonic() - snapshot.began),)
        self._update(over=over, took=took, **fields)

    def _on_event(self, event: dict) -> None:
        kind = event.get("type")
        snapshot = self.snapshot
        if kind == "environment_init":
            self._update(status=f"the trial takes the scene over: {event.get('message') or event.get('status')}")
        elif kind == "model_streaming_start":
            turn = event.get("turn_number") or 1
            again = "" if turn == 1 else f" (turn {turn})"
            self._enter(PROGRAM, writer=event.get("model_name") or "", program="", thinking="",
                        status=f"{event.get('model_name') or 'the program writer'} writes the program{again}; "
                               "the arm has not moved")
        elif kind == "model_streaming_delta":
            self._update(program=snapshot.program + (event.get("content_delta") or ""),
                         thinking=(snapshot.thinking + (event.get("reasoning_delta") or ""))[-THINKING_KEPT:])
        elif kind == "model_streaming_end":
            blocks = event.get("code_blocks") or []
            self._update(program="\n\n".join(blocks) or event.get("content") or snapshot.program,
                         status="the program is written")
        elif kind == "code_execution_start":
            self._enter(ROBOT, program=event.get("code") or snapshot.program,
                        status="the robot runs the program: SAM 3 finds the cubes, the arm moves")
        elif kind == "execution_step":
            self._step(event)
        elif kind == "code_execution_result":
            if not event.get("success"):
                lines = [line for line in (event.get("stderr") or "").splitlines() if line.strip()]
                self.say("the program ended with an error" + (f": {lines[-1]}" if lines else ""), "error")
            self._enter(CHECK, status="the program has run; the simulation checks the stack")
        elif kind == "trial_complete":
            cube, on = snapshot.order or ("?", "?")
            stacked = bool(event.get("task_completed"))
            if stacked:
                self.say(f"stacked: the {cube} cube is on the {on} cube (the simulation's rule holds)", "note")
                status = f"STACKED: the {cube} cube is on the {on} cube. {NEXT}"
            else:
                self.say(f"not stacked: the {cube} cube is not on the {on} cube (the simulation's rule)", "error")
                status = f"NOT stacked: the {cube} cube is not on the {on} cube. {NEXT}"
            self._finish(COMPLETE, stacked=stacked, reward=event.get("total_reward"), status=status)
        elif kind == "error":
            self._failure = str(event.get("message") or "no message")
            self.say(f"error from the server: {self._failure}", "error")
        elif kind == "state_update":
            state = event.get("state")
            if state == "error":
                self._finish(ERROR, status=f"the trial failed: {self._failure or 'the server gave no reason'}. {NEXT}")
            elif state == "idle":
                self.say("the trial was stopped", "note")
                self._finish(STOPPED_RUN, status=f"stopped: the trial was ended before its result. {NEXT}")
            elif state == "complete":
                self._finish(COMPLETE, status=f"the trial ended without a verdict. {NEXT}")

    def _step(self, event: dict) -> None:
        """A step the program logged. The server sends a step again when its text has grown (a
        SAM 3 call: asked, mask found, position), under the same number: it replaces the earlier."""
        snapshot = self.snapshot
        step = Step(int(event.get("step_index") or 0), str(event.get("tool_name") or "?"), str(event.get("text") or ""))
        steps = list(snapshot.steps)
        for place, earlier in enumerate(steps):
            if earlier.index == step.index:
                steps[place] = step
                break
        else:
            steps.append(step)
        fields = {"steps": tuple(steps)}
        pictures = event.get("images") or []
        if pictures and pictures[0] != self._picture_source:
            try:
                fields["picture"] = Image.open(io.BytesIO(base64.b64decode(pictures[0]))).convert("RGB")
            except (ValueError, OSError) as error:
                self.say(f"step {step.index}: its picture could not be read ({error})", "error")
            else:
                self._picture_source = pictures[0]
                self._pictures += 1
        if pictures:
            fields["picture_text"] = picture_caption(step)
        self._update(**fields)


class DemoStack:
    """The real parts around a session: the demo's server, Gemma, the camera reader, the microphone."""

    def __init__(self, log_dir: Path | str = "logs", *, model: str = "gemma4e-flash:e4b",
                 base_url: str = "http://127.0.0.1:8200") -> None:
        self.log_dir = Path(log_dir)
        self.model = model
        self.client = CapxClient(base_url)
        self.run = ""  # the server's run name
        self.gemma = self.config = self.camera = self.session = None
        self.server_up = False
        self._listener: threading.Thread | None = None
        self._listening: threading.Event | None = None
        self._listen_error: list[str] = []

    def _server(self, word: str, log_name: str | None = None) -> subprocess.CompletedProcess:
        """scripts/capx_demo_server.sh with one word. The script bounds each of its stages itself
        (its text gives the measurement behind each limit); no second limit is set here."""
        command = ["bash", str(SERVER_SCRIPT), word]
        if log_name is None:
            return subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, text=True)
        with open(self.log_dir / log_name, "w", encoding="utf-8") as log:
            return subprocess.run(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, text=True)

    def _server_ready(self, say: Callable[[str], None]) -> str:
        """The demo's server with its web server listening; returns the lines of the script's
        ``status``. The script's answer decides what is done: up (used as it is), still starting
        (a start whose caller is gone, for example a kernel that was restarted in the middle of
        its start cell: one wait for its ready line), or not up (started)."""
        start_log = self.log_dir / "demo-server-start.log"
        status = self._server("status")
        if status.returncode == 0:
            self.server_up = True
            say("the demo's server is up already; it is used as it is")
            return status.stdout
        # From here on a container may run that nothing else stops: close() stops it.
        self.server_up = True
        if status.returncode == STATUS_STARTING:
            say("the demo's server is still starting (a start that was begun before this one); "
                f"waiting until its web server listens; its output: {start_log}")
            word = "wait-ready"
        else:
            say("starting the demo's server (the container with the program writer, SAM 3 and the simulation; "
                f"its starts on 12 December 2026 took 36 s and 53 s); its output: {start_log}")
            word = "start"
        done = self._server(word, start_log.name)
        if done.returncode != 0:
            raise SetupFailure(f"scripts/capx_demo_server.sh {word} ended with status {done.returncode}; "
                               f"its output: {start_log}")
        status = self._server("status")
        if status.returncode != 0:
            raise SetupFailure(f"scripts/capx_demo_server.sh status ended with status {status.returncode} right "
                               f"after {word} had ended with 0:\n{status.stdout}")
        return status.stdout

    def start(self, say: Callable[[str], None] = print) -> "DemoStack":
        """Starts every part. A start that fails, or is interrupted, stops what it had started
        before the error goes on: the next start then begins with nothing in its way. (On
        12 December 2026 the camera reader failed after Gemma's server had been started; that
        server stayed, and FastFlowLM refuses a start beside it.)"""
        self.log_dir.mkdir(parents=True, exist_ok=True)
        # A kernel that ends in order closes every part. One that is ended from outside before
        # this has run through (a restart gives a kernel 5 s: jupyter_client's shutdown_wait_time)
        # still leaves no Gemma server: Linux ends that one (see _start_parts). The demo's server
        # then stays, and the next start uses it as it is.
        atexit.register(self.close)
        try:
            self._start_parts(say)
        except BaseException:
            try:
                self.close()
            except StopFailure as failure:
                logger.error("after the failed start: %s", failure)
            raise
        return self

    def _start_parts(self, say: Callable[[str], None]) -> None:
        from franka_capx_sam3.camera_stream import CameraStream
        from franka_capx_sam3.voice import gemma_robot_voice
        from franka_capx_sam3.voice.flm_server import FlmServer

        # 1. The demo's server: the program writer, SAM 3, Contact-GraspNet, PyRoKI and CaP-X's web
        # application with the simulation, in one container.
        began = time.perf_counter()
        status_text = self._server_ready(say)
        settings = settings_files(status_text)
        found = RUN_LINE.search(status_text)
        if len(settings) != 2 or found is None:
            raise SetupFailure(f"scripts/capx_demo_server.sh status did not name the run and both settings files:\n{status_text}")
        self.run = found.group(1)
        say(f"the demo's server at {self.client.base_url}, run {self.run}, after {time.perf_counter() - began:.1f} s")
        # 2. Gemma on the NPU, in a session of its own, and ended by Linux when this process ends
        # without having closed it: a kernel that is restarted or killed (flm_server.FlmServer
        # says why for both).
        began = time.perf_counter()
        self.gemma = FlmServer(self.model, self.log_dir / "flm-server.log", own_session=True,
                               ends_with_starter=True).start()
        self.config = gemma_robot_voice.Config(base_url=self.gemma.base_url, model=self.model, meter=False)
        say(f"Gemma 4 ({self.model}) on the NPU at {self.gemma.base_url} after {time.perf_counter() - began:.1f} s; "
            f"log {self.gemma.log_path}")
        # The first request pays for the instructions being read into the model: here, not at
        # the user's first command.
        say(f"Gemma 4 warmed up with one request, {gemma_robot_voice.warm_up(self.config):.1f} s")
        # 3. The session, and the camera of the simulation.
        config = self.config
        self.session = DemoSession(self.client, settings, lambda sentence: gemma_robot_voice.ask_text(config, sentence))
        began = time.perf_counter()
        self.camera = self.session.camera = CameraStream(
            self.client.camera_url, on_frame=self.session.changed.set).start(REQUEST_LIMIT_S)
        say(f"the simulation's camera: first frame after {time.perf_counter() - began:.2f} s")
        self.session.start()
        say("the scene is laid out; the live view shows it")

    def listen(self, device=None, wait_s: float = 10.0) -> bool:
        """Start the microphone; False, with the reason in the picture, when it cannot be opened.

        Asked again while the microphone is open (the notebook's live cell run a second time), it
        starts nothing: a second listener would send every sentence to Gemma twice."""
        from franka_capx_sam3.voice import gemma_robot_voice

        if self._listener is not None and self._listener.is_alive() and not self._listen_error:
            return True
        session, config = self.session, replace(self.config, device=device)
        stop, settled, error = threading.Event(), threading.Event(), []

        def on_frame(dbfs: float, speaking: bool) -> None:
            session.on_level(dbfs, speaking)
            settled.set()  # the microphone delivers

        def run() -> None:
            try:
                gemma_robot_voice.listen(config, on_command=session.command_received, stop_event=stop,
                                         on_frame=on_frame, on_event=session.voice_event)
            except Exception as exc:  # the microphone could not be opened, or it failed later
                error.append(f"{type(exc).__name__}: {exc}")
                session.microphone_failed(error[0])
            finally:
                settled.set()

        self._listening, self._listen_error = stop, error
        self._listener = threading.Thread(target=run, daemon=True, name="demo-microphone")
        self._listener.start()
        # One bounded wait for the first frame of sound, or for the listener's end.
        if not settled.wait(wait_s):
            stop.set()
            error.append(f"no sound from the microphone within {wait_s:.0f} s")
            session.microphone_failed(error[0])
        if error:
            return False
        session.say("listening; say a command", "note")
        return True

    def close(self) -> list[str]:
        """Stops everything that ``start`` and ``listen`` started. Returns what it has to say;
        raises StopFailure, with what was stopped and what was not, when the server's stop failed."""
        said = []
        atexit.unregister(self.close)
        if self._listening is not None:
            self._listening.set()
            if self._listener is not None and self._listener.is_alive():
                self._listener.join(timeout=5)
            self._listening = self._listener = None
            said.append("microphone closed")
        if self.session is not None:
            self.session.close()
            self.session = None
        if self.camera is not None:
            self.camera.close()
            self.camera = None
        if self.gemma is not None:
            self.gemma.close()
            self.gemma = None
            said.append("Gemma's server stopped")
        if self.server_up:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            stopped = self._server("stop", "demo-server-stop.log")
            self.server_up = False
            if stopped.returncode != 0:
                raise StopFailure("; ".join(said + [
                    f"scripts/capx_demo_server.sh stop ended with status {stopped.returncode}; "
                    f"its output: {self.log_dir / 'demo-server-stop.log'}"]))
            said.append("the demo's server stopped")
        return said
