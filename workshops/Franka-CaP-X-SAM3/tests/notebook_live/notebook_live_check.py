"""The notebook cube_stacking.ipynb against the real parts, driven the way a user drives it.

The notebook's own code cells are run in its own kernel ("Franka CaP-X SAM 3 notebooks"), in
the notebook's folder, in their order. Commands are then sent the way the notebook's output
sends them: the addresses are taken from the HTML the cells showed (the picture, the text box,
the buttons "new scene", "stop" and "stop everything") and asked for over HTTP, as the page
does when a sentence is typed or a button is pressed. What the demo then did is read from the
session inside the kernel (its snapshot, its results, its transcript) and from the demo's
server (through the notebook's own client).

Nothing is replaced: the demo's server with its container (the program writer GPT-OSS-20B,
SAM 3, the solver, the simulation), Gemma 4 on the NPU, the camera reader and the microphone
of this computer are the real ones. After the pattern of tests/test_demo_notebook.py of the
workshop SO-101_SmolVLA_SAM3 (commit a155311), which runs its notebook through the real kernel;
here the kernel is driven with jupyter_client, because the commands go in between the cells.

Part 1 (the first unit of every stage that was not measured before):
  the three cells in a row; the scene is there before any command; the camera, the microphone
  and the picture are live; the three cells a second time start nothing twice; two typed
  sentences that start nothing; "stop everything".
Part 2 (after the stop, in the same kernel, as a user who starts again):
  the three cells again; a trial for each order of the cubes by a typed sentence; a second
  stack command refused until a new scene; a new scene by the button and by the typed words;
  a trial stopped by the "stop" button while the robot runs; a trial after that stop, with
  "new scene" refused while it runs; "stop everything"; nothing is left running.

What decides: every trial that was not stopped reaches the simulation's verdict, and every
refusal, stop and new scene happens as the notebook's text says. Whether a cube ended up
stacked is the robot's result, not the notebook's; it is counted and reported, and it does
not decide this check (the success rates are in RESULTS.md).

Not covered here: a spoken command (the microphone is the real one and nobody speaks to it;
tests/voice_live/voice_live_check.py speaks to the listening code), and "stop everything"
pressed while a trial runs (tests/test_demo_session.py, with a stand-in server). Speech near
this computer during the check reaches the real microphone and may be taken as a command.

Each stage has its own limit: twice the largest time measured for it (the table below names
each measurement; a time measured in this run counts from then on). A stage that is measured
here for the first time is bounded by the bound its own code has. No wait is a sleep: each is
one bounded wait for the kernel's reply, for an event of the session or the view, or for the
page's answer.

    .venv/bin/python -u tests/notebook_live/notebook_live_check.py <run folder>

One line per step ("step k of n: ..."), one per timed stage. Exit status: 0 everything held;
1 something did not; 3 setup failure (nothing was started).
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import signal
import subprocess
import sys
import time
import traceback
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

WORKSHOP = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORKSHOP / "src"))

from jupyter_client.kernelspec import KernelSpecManager, NoSuchKernel  # noqa: E402
from jupyter_client.manager import KernelManager  # noqa: E402
from PIL import Image  # noqa: E402

from franka_capx_sam3 import demo, demo_console  # noqa: E402
from franka_capx_sam3.demo_page import PIXEL  # noqa: E402
from franka_capx_sam3.voice import flm_server  # noqa: E402

KERNEL = "franka-capx-sam3-notebooks"
NOTEBOOK = WORKSHOP / "notebooks" / "cube_stacking.ipynb"
WIDGET = "application/vnd.jupyter.widget-view+json"

# Seconds measured before this check, per stage. The limit of a stage is twice the largest time
# measured for it; what this run measures is added.
MEASURED = {
    # The kernel's start until it answers: 0.66 s (runs/notebook-live-1/kernel_once.log).
    "kernel start": 0.66,
    # An answer of the kernel or of the page that waits for nothing (the demo's state read, a
    # button taken, a picture sent). An empty execution took 0.004 s and one that imports the
    # view 0.02 s in a kernel that did nothing else (the same log); beside the render thread and
    # a running trial that is not measured. Bounded by the time in which this kernel starts and
    # answers at all, 0.66 s: an answer that waits for nothing has to come within that.
    "quick answer": 0.66,
    # The start cell: the server's start 53 s (runs/perception-check-2/start.log, 13:36:53 to
    # 13:37:46; the start before it took 36 s, runs/demo-20261212-125027/record.txt), Gemma's
    # server ready after 4.1 s and warmed up in 2.91 s (runs/voice-live-2/job.log), the first
    # layout drawn in 1.09 s (start.log, "DEMO SCENE READY").
    "start cell": 53 + 4.1 + 2.91 + 1.09,
    # A typed sentence to Gemma: 0.61 s to 0.78 s (runs/voice-live-2/job.log, 12 sentences).
    "typed sentence": 0.78,
    # A trial from its start to the server's word that it is over: 45.9 s and 32.8 s
    # (runs/perception-check-2/trial-1b.log and trial-2.log).
    "trial": 45.9,
    # From a trial's start to the first step of its program: 31.8 s and 25.9 s
    # (runs/demo-20261212-114607/trial-3.log, runs/perception-check-2/trial-1b.log).
    "first step": 31.8,
    # A new scene: 1.041 s by the server's own count (runs/perception-check-2/trial-2.log), 1.09 s
    # for the first one (start.log).
    "new scene": 1.09,
}
# Stages this check measures for the first time: the bound their own code has.
OWN = {
    # The live cell: DemoStack.listen waits at most 10 s for the microphone's first frame
    # (demo.py, wait_s); a view that takes over waits at most 5 s for the one before it
    # (demo_view.py, close).
    "live cell": 10.0 + 5.0,
    # "stop everything": the view's thread 5 s (demo_view.py), the microphone's thread 5 s
    # (demo.py, close), Gemma's server 10 s + 10 s (flm_server.py, close), the server script's
    # stop 32 s + 4 s (capx_demo_server.sh, stop_limit and session_end_limit). The script's stop
    # alone took 2 s (runs/perception-check-2/stop.log).
    "stop everything": 5.0 + 5.0 + 20.0 + 36.0,
    # After "stop" the trial's events end with the server's word that it stopped; the client
    # waits at most this long for the next event (capx_client.EVENT_LIMIT_S). The server
    # answered the stop request itself after 0.0 s (runs/demo-20261212-114607/trial-3.log).
    "stopped trial ends": demo.EVENT_LIMIT_S,
    # Three draws of the picture, one after the other: with a microphone the view draws again
    # by itself after the voice meter's silence time plus 0.1 s (demo_view.py, _arm_watchdog).
    "three draws": 3 * (demo_console.SILENT_AFTER_S + 0.1),
}

START_LINES = (
    "starting the demo's server",
    "the demo's server at http://127.0.0.1:8200, run ",
    "Gemma 4 (",
    "Gemma 4 warmed up with one request",
    "the simulation's camera: first frame after",
    "the scene is laid out; the live view shows it",
)
LISTENING = "listening to the microphone; say a command, or type one into the box"
KEEPS_RUNNING = 'the demo keeps running; press "stop everything" to end it'
STOP_SAID = ["microphone closed", "Gemma's server stopped", "the demo's server stopped"]
PICTURE = re.compile(r'<img src="(http://127\.0\.0\.1:\d+/[^/"]+)/picture"')
# A button's press asks the page for an address as an image: ...src='<address>&n='+Date.now().
BUTTON = re.compile(r"""onclick="[^"]*?\.src='([^']+)&n='\+Date\.now\(\)[^"]*">([^<]+)</button>""")
TYPED = "/do?action=command&text='+encodeURIComponent(this.value)"

# Defined in the kernel beside the notebook's names; they only read.
HELPERS = '''
import json as _json
import time as _time
from franka_capx_sam3.demo import REQUEST_LIMIT_S as _REQUEST_LIMIT_S


def _facts(ask_server=True):
    session, control = stack.session, globals().get("stop")
    facts = {
        "run": stack.run, "session": session is not None,
        "stop_done": control is not None and control.done.is_set(),
        "stop_pressed": control is not None and control.pressed,
        "stop_said": "" if control is None else control.said,
        "listener": None if stack._listener is None else id(stack._listener),
    }
    if session is not None:
        s, newest, voice = session.snapshot, stack.camera.newest, session.voice
        facts.update(
            stage=s.stage, over=s.over, status=s.status, order=list(s.order) if s.order else None,
            stacked=s.stacked, reward=s.reward, took=[[stage, seconds] for stage, seconds in s.took],
            steps=[[step.index, step.tool] for step in s.steps], program_characters=len(s.program),
            has_picture=s.picture is not None, picture_text=s.picture_text, results=session.results,
            transcript=[list(line) for line in session.transcript][-16:], idle=session.idle.is_set(),
            camera_frame=newest[0] if newest else 0, camera_error=stack.camera.error,
            voice_available=voice.available, voice_error=voice.error,
            voice_age=_time.monotonic() - voice.time, page=view.page.base, draws=view.frames,
            server=stack.client.scene_state(_REQUEST_LIMIT_S) if ask_server else None,
        )
    print("FACT " + _json.dumps(facts))


def _draws(count, bound):
    """Waits once for each of `count` successive draws of the view."""
    seen = 0
    for _ in range(count):
        view.drawn.clear()
        seen += view.drawn.wait(bound)
    voice = stack.session.voice
    print("FACT " + _json.dumps({"seen": seen, "voice_available": voice.available,
                                 "voice_age": _time.monotonic() - voice.time}))
'''


class Failed(Exception):
    """Something the notebook is to do did not happen."""


class SetupFailure(Exception):
    """What must be put right before the check can run; never a result of it."""


@dataclass
class Outputs:
    """What one execution showed, as a notebook would show it under the cell."""

    stdout: str = ""
    stderr: str = ""
    html: list = field(default_factory=list)
    widgets: int = 0
    error: str = ""


def say(text: str) -> None:
    print(text, flush=True)


def need(holds: bool, otherwise: str) -> None:
    if not holds:
        raise Failed(otherwise)


def buttons(html: str) -> dict:
    """{label: the address the button asks for} of the buttons in a cell's HTML."""
    return {label: url for url, label in BUTTON.findall(html)}


def tail(facts: dict) -> str:
    return " | ".join(f"[{kind}] {text}" for text, kind in facts.get("transcript", []))


def server_status() -> subprocess.CompletedProcess:
    return subprocess.run(["bash", str(demo.SERVER_SCRIPT), "status"], stdin=subprocess.DEVNULL,
                          capture_output=True, text=True)


class Check:
    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir
        self.largest = dict(MEASURED)
        self.times: list = []
        self.manager = self.client = None
        self.demo_up = False  # a start cell was sent and "stop everything" has not been seen to end
        self.busy = False  # an execution ran into its limit: the kernel may still be at it
        notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        self.cells = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
        self.run = self.base = self.stop_url = ""
        self.buttons: dict = {}
        self.verdicts: list = []

    # -- limits and timed stages ---------------------------------------------------------

    def limit_of(self, stage: str) -> float:
        return 2 * self.largest[stage] if stage in self.largest else OWN[stage]

    def timed(self, stage: str, action):
        """Runs ``action(limit)`` with the stage's limit; its time counts for the stage from now on."""
        limit = self.limit_of(stage)
        began = time.perf_counter()
        value = action(limit)
        seconds = time.perf_counter() - began
        self.times.append({"stage": stage, "seconds": round(seconds, 3), "limit": round(limit, 3)})
        say(f"    {stage}: {seconds:.2f} s (limit {limit:.2f} s)")
        need(seconds <= limit, f"{stage} took {seconds:.2f} s, more than its limit of {limit:.2f} s")
        self.largest[stage] = max(self.largest.get(stage, 0.0), seconds)
        return value

    # -- the kernel ----------------------------------------------------------------------

    def start_kernel(self) -> None:
        began = time.perf_counter()
        self.manager = KernelManager(kernel_name=KERNEL)
        self.manager.start_kernel(cwd=str(NOTEBOOK.parent))
        self.client = self.manager.client()
        self.client.start_channels()
        limit = self.limit_of("kernel start")
        try:
            self.client.wait_for_ready(timeout=limit)
        except RuntimeError as error:
            raise Failed(f"the kernel {KERNEL} was not ready within {limit:.2f} s: {error}") from error
        say(f"the kernel {KERNEL} answers after {time.perf_counter() - began:.2f} s (limit {limit:.2f} s)")
        self.execute(HELPERS, self.limit_of("quick answer"), "defining the check's readers in the kernel")

    def execute(self, code: str, limit: float, what: str) -> Outputs:
        """One execution in the kernel: one bounded wait for its end."""
        out = Outputs()

        def hook(message: dict) -> None:
            kind, content = message["header"]["msg_type"], message["content"]
            if kind == "stream":
                setattr(out, content["name"], getattr(out, content["name"]) + content["text"])
            elif kind in ("display_data", "execute_result"):
                data = content.get("data", {})
                if "text/html" in data:
                    out.html.append(data["text/html"])
                if WIDGET in data:
                    out.widgets += 1
            elif kind == "error":
                out.error = "%s: %s" % (content.get("ename"), content.get("evalue"))

        try:
            reply = self.client.execute_interactive(code, timeout=limit, allow_stdin=False, output_hook=hook)
        except TimeoutError:
            self.busy = True
            raise Failed(f"{what}: the kernel had not finished after {limit:.2f} s; it had printed:\n"
                         f"{out.stdout}{out.stderr}") from None
        if reply["content"]["status"] != "ok":
            raise Failed(f"{what} ended with an error: {out.error or reply['content'].get('evalue')}\n"
                         f"{out.stdout}{out.stderr}")
        return out

    def run_cell(self, index: int, stage: str) -> Outputs:
        out = self.timed(stage, lambda limit: self.execute(self.cells[index], limit, f"code cell {index + 1}"))
        for line in out.stdout.splitlines():
            say(f"      | {line}")
        return out

    def wait_in_kernel(self, stage: str, expression: str, what: str) -> None:
        """One bounded wait inside the kernel for an event of the session, the view or the stop
        control; ``expression`` is that wait, with {limit} for its bound."""
        def action(limit: float) -> None:
            out = self.execute(f"print('WAIT', bool({expression.format(limit=round(limit, 3))}))",
                               limit + self.limit_of("quick answer"), what)
            need("WAIT True" in out.stdout, f"{what}: that did not happen within {limit:.2f} s")

        self.timed(stage, action)

    def facts(self, call: str = "_facts()", stage: str = "quick answer") -> dict:
        out = self.timed(stage, lambda limit: self.execute(call, limit, "reading the demo's state in the kernel"))
        lines = [line for line in out.stdout.splitlines() if line.startswith("FACT ")]
        need(bool(lines), f"the kernel did not print the demo's state: {out.stdout!r}")
        return json.loads(lines[-1][5:])

    # -- the page, asked as the notebook's output asks it ----------------------------------

    def ask_page(self, stage: str, url: str, what: str) -> None:
        def action(limit: float) -> None:
            try:
                with urllib.request.urlopen(f"{url}&n={time.time_ns() // 1_000_000}", timeout=limit) as response:
                    body = response.read()
            except OSError as error:
                raise Failed(f"{what}: the page did not answer within {limit:.2f} s, or refused: {error}") from error
            need(body == PIXEL, f"{what}: the page's answer is not the one-pixel picture")

        self.timed(stage, action)

    def type(self, sentence: str) -> None:
        """A sentence typed into the text box and sent with Enter."""
        say(f"    typed: {sentence!r}")
        quoted = urllib.parse.quote(sentence, safe="~()*!.'-_")  # as the page's encodeURIComponent
        self.ask_page("typed sentence", f"{self.base}/do?action=command&text={quoted}", f"the typed sentence {sentence!r}")

    def picture(self, base: str, save_as: str | None = None) -> None:
        """One connection to the picture's address: the newest picture comes at once."""
        def action(limit: float) -> bytes:
            try:
                with urllib.request.urlopen(base + "/picture", timeout=limit) as response:
                    kind = response.headers.get("Content-Type", "")
                    need("multipart/x-mixed-replace" in kind, f"the picture's address answers with {kind!r}")
                    length = None
                    while True:  # the header lines of the first part
                        line = response.readline()
                        need(bool(line), "the picture's stream ended before its first picture")
                        if line.lower().startswith(b"content-length:"):
                            length = int(line.split(b":", 1)[1])
                        elif line == b"\r\n" and length is not None:
                            break
                    return response.read(length)
            except OSError as error:
                raise Failed(f"the picture's address {base}/picture did not answer within {limit:.2f} s: {error}") from error

        data = self.timed("quick answer", action)
        size = Image.open(io.BytesIO(data)).size
        need(data[:2] == b"\xff\xd8" and size == demo_console.FRAME_SIZE,
             f"the picture is not a JPEG of {demo_console.FRAME_SIZE}: {size}")
        if save_as:
            (self.run_dir / save_as).write_bytes(data)
            say(f"    the picture as the page shows it now: {self.run_dir / save_as} ({len(data)} bytes)")

    # -- what is checked more than once ------------------------------------------------------

    def run_all(self, started_already: bool) -> None:
        """The three code cells in a row, as "Run All" runs them."""
        self.demo_up = True
        start = self.run_cell(0, "quick answer" if started_already else "start cell")
        need(not start.stderr.strip(), "the start cell wrote to the error output:\n" + start.stderr)
        if started_already:
            line = "the demo is started already (run %s); nothing is started a second time" % self.run
            need(line in start.stdout, f"the start cell, run again, did not say {line!r}: {start.stdout!r}")
        else:
            for line in START_LINES:
                need(line in start.stdout, f"the start cell did not print {line!r}")
            self.run = re.search(r"run (\S+), after", start.stdout).group(1)
        live = self.run_cell(1, "live cell")
        need(len(live.html) == 1 and live.widgets == 0, f"the live cell showed {len(live.html)} HTML outputs "
             f"and {live.widgets} widgets; it is to show one HTML output and no widget")
        found = PICTURE.search(live.html[0])
        need(found is not None, "the live cell's output has no picture served from 127.0.0.1")
        need(TYPED in live.html[0], "the live cell's text box does not send what is typed as a command")
        self.base, self.buttons = found.group(1), buttons(live.html[0])
        need({"new scene", "stop"} <= set(self.buttons), f"the live cell's buttons are {sorted(self.buttons)}")
        if live.stderr.strip():
            say("    NOTE: the live cell wrote to the error output, which a notebook shows under the cell:")
            for line in live.stderr.strip().splitlines():
                say(f"      ! {line}")
        if LISTENING not in live.stdout:
            why = self.facts().get("voice_error")
            raise Failed(f"the live cell did not open the microphone ({why}); it printed {live.stdout!r}")
        stop = self.run_cell(2, "quick answer")
        need(len(stop.html) == 1 and stop.widgets == 0, "the stop cell is to show one HTML output and no widget")
        need("stop everything" in buttons(stop.html[0]), 'the stop cell shows no button "stop everything"')
        self.stop_url = buttons(stop.html[0])["stop everything"]
        need(KEEPS_RUNNING in stop.stdout, f"the stop cell did not print {KEEPS_RUNNING!r}")

    def need_scene(self, facts: dict, when: str) -> None:
        """A drawn layout waits and nothing of a trial is in the picture."""
        need(facts["session"] and facts["stage"] == demo_console.COMMAND and facts["status"] == demo.READY
             and facts["over"] == "" and not facts["steps"] and facts["idle"],
             f"{when}: the picture does not show a scene that waits for a command: stage {facts.get('stage')!r}, "
             f"status {facts.get('status')!r}; transcript: {tail(facts)}")
        need(facts["server"]["scene_waits"] is True and facts["server"]["trial_runs"] is False,
             f"{when}: the demo's server says {facts['server']}")
        need(facts["camera_frame"] >= 1 and facts["camera_error"] is None,
             f"{when}: the camera reader holds frame {facts['camera_frame']}, error {facts['camera_error']!r}")

    def new_scene(self, by: str) -> None:
        if by == "button":
            self.ask_page("quick answer", self.buttons["new scene"], 'the button "new scene"')
        else:
            self.type(by)
        self.wait_in_kernel("new scene", "stack.session.wait_idle({limit})", "the new scene")
        facts = self.facts()
        self.need_scene(facts, f"after a new scene by {by!r}")
        say(f"    a new layout waits (the camera's frame {facts['camera_frame']})")

    def trial(self, number: int, cube: str, on: str, during=None) -> None:
        sentence = f"put the {cube} cube on the {on} cube"
        before = self.facts()
        self.type(sentence)
        if during is not None:
            during()
        self.wait_in_kernel("trial", "stack.session.wait_idle({limit})", f"trial {number} to its end")
        facts = self.facts()
        need(len(facts["results"]) == len(before["results"]) + 1,
             f"trial {number}: no trial was started for {sentence!r}; transcript: {tail(facts)}")
        result = facts["results"][-1]
        need(facts["over"] == demo_console.COMPLETE and result["over"] == demo_console.COMPLETE,
             f"trial {number} did not reach the simulation's verdict: it ended as {facts['over']!r}, "
             f"status {facts['status']!r}; transcript: {tail(facts)}")
        need(facts["order"] == [cube, on] and result["order"] == demo.order_name(cube, on),
             f"trial {number} ran the order {facts['order']}, not {cube} on {on}")
        took = dict(facts["took"])
        need(set(took) == set(demo_console.STAGES) and all(
            isinstance(took[stage], float) for stage in demo_console.STAGES[1:]),
            f"trial {number}: the stage strip does not hold all five stages with their seconds: {facts['took']}")
        need(result["steps"] >= 1 and result["pictures"] >= 1 and result["program_characters"] > 0
             and facts["has_picture"], f"trial {number}: steps {result['steps']}, SAM 3 pictures "
             f"{result['pictures']}, program characters {result['program_characters']}")
        need(facts["camera_frame"] > before["camera_frame"],
             f"trial {number}: the camera reader got no new frame ({before['camera_frame']} before, "
             f"{facts['camera_frame']} after)")
        need(isinstance(facts["stacked"], bool), f"trial {number}: no verdict in the picture")
        self.verdicts.append((number, cube, on, facts["stacked"]))
        seconds = ", ".join(f"{stage} {took[stage]:.1f} s" for stage in demo_console.STAGES[1:])
        say(f"    trial {number}, {cube} on {on}: {'STACKED' if facts['stacked'] else 'NOT stacked'}; {seconds}; "
            f"{result['steps']} steps, {result['pictures']} SAM 3 pictures, a program of "
            f"{result['program_characters']} characters; camera frames {before['camera_frame']} -> {facts['camera_frame']}")
        self.picture(self.base, f"trial-{number}.jpg")

    def press_stop_everything(self) -> None:
        def action(limit: float) -> None:
            began = time.perf_counter()
            # The button says "everything is stopped" when this answer comes, and that the stop
            # failed when it does not: the answer is part of what the user sees.
            try:
                with urllib.request.urlopen(f"{self.stop_url}&n={time.time_ns() // 1_000_000}", timeout=limit) as response:
                    body = response.read()
            except OSError as error:
                raise Failed(f'the page did not answer the press of "stop everything", so the button would say '
                             f"that the stop failed: {error}") from error
            need(body == PIXEL, 'the page\'s answer to "stop everything" is not the one-pixel picture')
            rest = round(max(0.0, limit - (time.perf_counter() - began)), 3)
            out = self.execute(f"print('WAIT', stop.done.wait({rest}))", rest + self.limit_of("quick answer"),
                               'the end of "stop everything"')
            need("WAIT True" in out.stdout, f'"stop everything" had not ended after {limit:.2f} s')

        self.timed("stop everything", action)
        facts = self.facts()
        need(facts["stop_pressed"] and facts["stop_done"] and not facts["session"],
             f'after "stop everything" the kernel says {facts}')
        need(facts["stop_said"].splitlines() == STOP_SAID, f'"stop everything" reported {facts["stop_said"]!r}')
        self.need_nothing_runs()
        self.demo_up = False
        say("    stopped: " + "; ".join(STOP_SAID))

    def need_nothing_runs(self) -> None:
        status = server_status()
        need(status.returncode == 1, f"scripts/capx_demo_server.sh status ended with {status.returncode}, not 1: "
             f"{status.stdout.strip()} {status.stderr.strip()}")
        left = flm_server.other_servers()
        need(not left, "a Gemma server is still running: " + " | ".join(left))
        say(f"    the server script says: {status.stdout.strip()}; no flm serve runs")

    # -- the steps ---------------------------------------------------------------------------

    def step_first_run(self) -> None:
        self.run_all(started_already=False)

    def step_scene_is_live(self) -> None:
        facts = self.facts()
        self.need_scene(facts, "before any command")
        need(not facts["stop_done"] and not facts["stop_pressed"], "the stop cell stopped the demo by being run")
        need(facts["voice_available"], f"the microphone delivers no frames: {facts['voice_error']!r}")
        bound = demo_console.SILENT_AFTER_S + 0.1
        drawn = self.facts(f"_draws(3, {bound})", "three draws")
        need(drawn["seen"] == 3 and drawn["voice_available"] and drawn["voice_age"] < demo_console.SILENT_AFTER_S,
             f"with the microphone open the picture was drawn {drawn['seen']} of 3 times and the last sound frame "
             f"is {drawn['voice_age']:.2f} s old")
        self.picture(self.base, "part-1-scene.jpg")
        self.picture(self.base)  # a second connection, as a notebook moved into another window makes
        say(f"    scene shown, stage {facts['stage']}; camera frame {facts['camera_frame']}; the microphone's last "
            f"frame {drawn['voice_age']:.2f} s old; two connections each got the picture")

    def step_run_again(self) -> None:
        before, first_base = self.facts(), self.base
        self.run_all(started_already=True)
        after = self.facts()
        need(after["run"] == before["run"] and after["page"] == before["page"] == self.base == first_base,
             "running the cells again made a second server run or a second page")
        need(after["listener"] == before["listener"] and after["listener"] is not None,
             "running the live cell again opened a second microphone")
        need(len(flm_server.other_servers()) == 1, f"flm serve processes: {flm_server.other_servers()}")
        self.need_scene(after, "after the cells ran a second time")
        self.picture(first_base)
        say("    the same server run, the same page, the same microphone, one Gemma server; the picture is still served")

    def step_sentences_that_start_nothing(self) -> None:
        self.type("stack the red cube")
        facts = self.facts()
        need(any(kind == "error" and text.startswith("refused: say which cube") for text, kind in facts["transcript"]),
             f'"stack the red cube" was not refused for its missing second cube; transcript: {tail(facts)}')
        self.type("is the green cube on the red cube")
        facts = self.facts()
        need(any(kind == "call" and text.startswith("-> no command") for text, kind in facts["transcript"]),
             f"a question was not taken as no command; transcript: {tail(facts)}")
        need(facts["results"] == [], f"a trial was started: {facts['results']}")
        self.need_scene(facts, "after two sentences that start nothing")
        say("    one refused (the second cube is missing), one taken as no command; no trial, the scene still waits")

    def step_second_start(self) -> None:
        old_base = self.base
        self.run_all(started_already=False)
        facts = self.facts()
        self.need_scene(facts, "after the second start")
        need(self.base != old_base and facts["page"] == self.base, "the second start did not make a page of its own")
        self.picture(self.base, "part-2-scene.jpg")

    def step_trial_1(self) -> None:
        self.trial(1, "red", "green")

    def step_refused_without_new_scene(self) -> None:
        before = self.facts()
        self.type("put the green cube on the red cube")
        # The worker asks the server for the scene's state and refuses.
        self.wait_in_kernel("quick answer", "stack.session.wait_idle({limit})", "the refusal")
        facts = self.facts()
        need(len(facts["results"]) == len(before["results"]), "a second trial was started on the used scene")
        need(any(kind == "error" and text.startswith("refused: the cubes lie where the last trial left them")
                 for text, kind in facts["transcript"]), f"no refusal in the transcript: {tail(facts)}")
        need(facts["over"] == demo_console.COMPLETE, "the result of the trial before did not stay in view")
        say("    refused: the cubes lie where the last trial left them; the result stays in view")

    def step_new_scene_by_button(self) -> None:
        self.new_scene("button")

    def step_trial_2(self) -> None:
        self.trial(2, "green", "red")

    def step_new_scene_typed(self) -> None:
        self.new_scene("new scene")

    def step_stopped_trial(self) -> None:
        before = self.facts()
        self.type("put the red cube on the green cube")
        self.wait_in_kernel(
            "first step",
            "stack.session.wait_until(lambda s: bool(s.over) or (s.stage == 'robot' and len(s.steps) > 0), {limit})",
            "trial 3 until the first step of its program")
        mid = self.facts("_facts(ask_server=False)")
        need(mid["over"] == "" and mid["stage"] == demo_console.ROBOT and mid["steps"],
             f"trial 3 is not running its program: stage {mid['stage']!r}, ended {mid['over']!r}; transcript: {tail(mid)}")
        say(f"    the robot runs the program ({len(mid['steps'])} steps so far); pressing \"stop\"")
        self.ask_page("quick answer", self.buttons["stop"], 'the button "stop"')
        self.wait_in_kernel("stopped trial ends", "stack.session.wait_idle({limit})", "the stopped trial's end")
        facts = self.facts()
        need(len(facts["results"]) == len(before["results"]) + 1 and facts["results"][-1]["over"] == demo_console.STOPPED_RUN
             and facts["over"] == demo_console.STOPPED_RUN,
             f"trial 3 did not end as stopped: {facts['over']!r}, status {facts['status']!r}; transcript: {tail(facts)}")
        need(facts["server"]["trial_runs"] is False, f"after the stop the server says {facts['server']}")
        self.picture(self.base, "trial-3-stopped.jpg")
        say(f"    stopped after {len(facts['steps'])} steps; the picture says: {facts['status']}")

    def step_new_scene_after_stop(self) -> None:
        self.new_scene("button")

    def step_trial_after_stop(self) -> None:
        def during() -> None:
            self.ask_page("quick answer", self.buttons["new scene"], 'the button "new scene" while the trial runs')
            facts = self.facts("_facts(ask_server=False)")
            need(any(kind == "error" and text.startswith("refused: the trial green on red is under way")
                     for text, kind in facts["transcript"]),
                 f'"new scene" was not refused while the trial runs; transcript: {tail(facts)}')
            say('    "new scene" while the trial runs: refused, nothing is queued')

        self.trial(4, "green", "red", during)

    def step_stop_everything(self) -> None:
        self.press_stop_everything()

    def step_nothing_left(self) -> None:
        self.need_nothing_runs()
        began = time.perf_counter()
        self.client.stop_channels()
        self.manager.shutdown_kernel(now=False)  # the kernel manager's own bound, then it ends the kernel
        need(not self.manager.is_alive(), "the kernel is still alive after its shutdown")
        say(f"    the kernel ended {time.perf_counter() - began:.2f} s after it was asked to")
        self.manager = None

    def steps(self) -> list:
        return [
            ("part 1: the three cells in a row, as Run All runs them", self.step_first_run),
            ("part 1: the scene is there before any command; camera, microphone and picture are live", self.step_scene_is_live),
            ("part 1: the three cells a second time start nothing twice", self.step_run_again),
            ("part 1: two typed sentences that start nothing", self.step_sentences_that_start_nothing),
            ('part 1: "stop everything" is pressed', self.step_stop_everything),
            ("part 2: the three cells again, after the stop", self.step_second_start),
            ("part 2: trial 1, typed: the red cube on the green cube", self.step_trial_1),
            ("part 2: a second stack command on the used scene is refused", self.step_refused_without_new_scene),
            ('part 2: a new scene by the button "new scene"', self.step_new_scene_by_button),
            ("part 2: trial 2, typed: the green cube on the red cube", self.step_trial_2),
            ('part 2: a new scene by the typed words "new scene"', self.step_new_scene_typed),
            ('part 2: trial 3 is stopped by the button "stop" while the robot runs its program', self.step_stopped_trial),
            ("part 2: a new scene after the stop", self.step_new_scene_after_stop),
            ('part 2: trial 4 after the stop; "new scene" is refused while it runs', self.step_trial_after_stop),
            ('part 2: "stop everything" is pressed', self.step_stop_everything),
            ("part 2: nothing is left running; the kernel is shut down", self.step_nothing_left),
        ]

    # -- before and after ----------------------------------------------------------------------

    def ready(self) -> None:
        """What must hold before anything is started; seconds."""
        try:
            spec = KernelSpecManager().get_kernel_spec(KERNEL)
        except NoSuchKernel:
            raise SetupFailure(f"no kernel {KERNEL}: notebooks/run_notebooks.sh --kernel-only registers it") from None
        python = WORKSHOP / ".venv" / "bin" / "python"
        if spec.argv[0] != str(python):
            raise SetupFailure(f"the kernel {KERNEL} runs {spec.argv[0]}, not {python}")
        if len(self.cells) != 3:
            raise SetupFailure(f"{NOTEBOOK} has {len(self.cells)} code cells; this check is written for its three")
        status = server_status()
        if status.returncode != 1:
            raise SetupFailure("the demo's server is up already (or its state cannot be read); this check starts "
                               f"and stops its own: {status.stdout.strip()} {status.stderr.strip()}")
        others = flm_server.other_servers()
        if others:
            raise SetupFailure("an flm serve runs already and would share the NPU: " + " | ".join(others))
        load, processors = os.getloadavg()[0], os.cpu_count()
        if load >= processors:
            raise SetupFailure(f"the load is {load:.1f} on {processors} processors")
        say(f"ready: kernel {KERNEL} with {python}; the demo's server is not up; no flm serve runs; "
            f"load {load:.1f} on {processors} processors")

    def cleanup(self) -> None:
        """Leaves nothing running, whatever happened before."""
        if self.manager is not None and self.demo_up:
            say("---- cleanup: the demo may still be up; the kernel is asked to stop it")
            try:
                if self.busy:
                    self.manager.interrupt_kernel()
                out = self.execute("print(stack.close() if 'stack' in globals() else 'no stack was made')",
                                   OWN["stop everything"], "the cleanup's stop")
                say("    " + out.stdout.strip())
            except Exception as error:  # the fallback below stops what is left
                say(f"    the kernel did not stop the demo: {error}")
        if self.manager is not None:
            self.client.stop_channels()
            self.manager.shutdown_kernel(now=True)
            self.manager = None
        status = server_status()
        if status.returncode != 1:  # up, or still starting
            say("---- cleanup: the demo's server is still up or starting; scripts/capx_demo_server.sh stop")
            stopped = subprocess.run(["bash", str(demo.SERVER_SCRIPT), "stop"], stdin=subprocess.DEVNULL,
                                     capture_output=True, text=True)
            say(f"    stop ended with status {stopped.returncode}: {stopped.stdout.strip()} {stopped.stderr.strip()}")
        left = flm_server.other_servers()
        say("at the end: the server script says %r; flm serve processes: %s" % (
            server_status().stdout.strip(), " | ".join(left) if left else "none"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path, help="the run folder: pictures and the measured times go here")
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)

    def ended_from_outside(*_) -> None:
        raise Failed("the job's time limit ended the check")

    signal.signal(signal.SIGTERM, ended_from_outside)
    check = Check(args.folder)
    try:
        check.ready()
    except SetupFailure as failure:
        say(f"SETUP FAILURE: {failure}")
        return 3
    steps, number, title, ok = check.steps(), 0, "the kernel's start", False
    began_all = time.perf_counter()
    try:
        check.start_kernel()
        for number, (title, step) in enumerate(steps, 1):
            say(f"step {number} of {len(steps)}: {title}")
            began = time.perf_counter()
            step()
            say(f"step {number} of {len(steps)} done in {time.perf_counter() - began:.1f} s "
                f"({time.perf_counter() - began_all:.0f} s since the start)")
        ok = True
    except Failed as failure:
        say(f"FAILED in step {number} of {len(steps)} ({title}): {failure}")
    except Exception:  # an error of the check itself is a failure too, with its place
        say(f"FAILED in step {number} of {len(steps)} ({title}), by an error of the check itself:")
        say(traceback.format_exc())
    finally:
        check.cleanup()
        (args.folder / "stage-seconds.json").write_text(json.dumps(check.times, indent=1) + "\n", encoding="utf-8")
    stacked = sum(1 for *_, verdict in check.verdicts if verdict)
    say(f"trials that reached the simulation's verdict: {len(check.verdicts)}; stacked: {stacked} "
        "(the robot's result; it does not decide this check)")
    say("RESULT: %s" % ("the notebook did everything this check asks of it" if ok else "the check failed"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
