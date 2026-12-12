"""Tests of DemoSession in src/franka_capx_sam3/demo.py: the rules of the live
demo and the stages of its picture. The session talks here to a stand-in for
the demo's server that keeps the two facts the real one keeps (a layout
waits; a trial runs) and sends a trial's events in the order CaP-X sends them
(taken from the trials of 12 December 2026 through the real server). That
proves the session's side only. That the real server, Gemma and the
simulation behave this way is proved by the notebook's live check
(tests/notebook_live/notebook_live_check.py), which runs them.

They prove:
- at its start the session shows the layout the server holds, asks for one
  when none waits, and starts nothing when a foreign trial runs;
- a stack command starts one trial with the settings file of that order; the
  picture's stages follow the events (program, robot, check), a SAM 3 step
  that is sent again replaces its earlier line, its picture is taken once,
  and the result is kept, stacked or not;
- the caption of a SAM 3 step's picture names the step and what SAM 3 looked
  for, read from the sentence the workshop's own function logs (taken from
  that function's text); any other step's picture is captioned with its
  function and first line;
- after a trial a stack command is refused until a new scene was drawn;
- while a trial runs every command but "stop" is refused and nothing is
  queued; "stop" asks the server to stop that trial and the picture says
  stopped; closing the session stops a running trial too;
- a stack command without the second cube, a sentence that is no command and
  a Gemma that does not answer start nothing;
- a trial the server reports as failed is shown as failed;
- the microphone's level, its failure and a half-heard command reach the
  picture's state;
- the lines `scripts/capx_demo_server.sh status` prints are read into the
  run's name and the two settings files (the lines are taken from the script);
- DemoStack, with prepared answers in place of the server script: a server
  that is up is used, one that is not up is started, and one that is still
  starting (a start whose caller is gone) is waited for and not taken for
  ready; the exit status for "starting" is the script's own; a start that
  fails after its first parts stops them before the error goes on; a
  stop of the server that fails is raised with what was stopped; and Gemma's
  server is asked for in a session of its own and to end with this process
  (what that does is proved in tests/test_voice_flm_server.py).

Run: python3 -m unittest discover -s workshops/Franka-CaP-X-SAM3/tests -v
"""

import asyncio
import base64
import io
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from PIL import Image

WORKSHOP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSHOP / "src"))

from franka_capx_sam3 import demo  # noqa: E402
from franka_capx_sam3.capx_client import CapxServerError  # noqa: E402
from franka_capx_sam3.demo import DemoSession  # noqa: E402
from franka_capx_sam3.demo_console import (  # noqa: E402
    CHECK, COMMAND, COMPLETE, ERROR, PROGRAM, ROBOT, SCENE, STOPPED_RUN, Step, stage_states,
)
from franka_capx_sam3.voice import commands, flm_server  # noqa: E402

LIMIT_S = 10  # the bound of each wait of these tests
SESSION_ID = "session-stand-in"
SETTINGS = {"red-on-green": "/container/settings-red-on-green.yaml",
            "green-on-red": "/container/settings-green-on-red.yaml"}
RED_ON_GREEN, GREEN_ON_RED = "put the red cube on the green cube", "put the green cube on the red cube"
CALLS = {
    RED_ON_GREEN: (commands.STACK, "red", "green"),
    GREEN_ON_RED: (commands.STACK, "green", "red"),
    "stack the red cube": (commands.STACK, "red", ""),
    "new scene": (commands.SIMPLE["new"], "", ""),
    "stop": (commands.SIMPLE["stop"], "", ""),
    "the red cube is small": (commands.UNKNOWN, "", ""),
}
PROGRAM_TEXT = "home_pose()\npose = get_object_pose('red cube')"


def picture_text(colour: tuple) -> str:
    out = io.BytesIO()
    Image.new("RGB", (64, 64), colour).save(out, format="JPEG")
    return base64.b64encode(out.getvalue()).decode()


PICTURE = picture_text((200, 30, 30))


def event(kind: str, **fields) -> dict:
    return {"type": kind, "session_id": SESSION_ID, **fields}


def step(index: int, tool: str, text: str, images=()) -> dict:
    return event("execution_step", block_index=0, step_index=index, tool_name=tool, text=text, images=list(images),
                 highlight=False)


def trial_events(stacked: bool = True) -> list:
    """One trial's events in CaP-X's order; the SAM 3 step is sent three times, as its text grows."""
    asked = "Running SAM3 text-prompt segmentation for 'red cube'"
    return [
        event("state_update", state="loading_config"),
        event("state_update", state="running"),
        event("environment_init", status="starting", message="Starting environment"),
        event("model_streaming_start", phase="initial", turn_number=1, model_name="gpt-oss-20b"),
        event("model_streaming_delta", content_delta="home_pose()\n", reasoning_delta=""),
        event("model_streaming_delta", content_delta="pose = get_object_pose('red cube')", reasoning_delta=""),
        event("model_streaming_end", content="```python\n" + PROGRAM_TEXT + "\n```", code_blocks=[PROGRAM_TEXT],
              decision="initial"),
        event("code_execution_start", block_index=0, code=PROGRAM_TEXT),
        step(0, "home_pose", "Moving to home pose"),
        step(1, "SAM3 Segmentation", asked),
        step(1, "SAM3 Segmentation", asked + "\nBest detection score: 0.953", [PICTURE]),
        step(1, "SAM3 Segmentation", asked + "\nBest detection score: 0.953\nPosition: [0.1, 0.2, 0.83]", [PICTURE]),
        event("code_execution_result", block_index=0, success=True, stdout="", stderr="",
              reward=1.0 if stacked else 0.0, task_completed=stacked),
        event("trial_complete", success=True, total_reward=1.0 if stacked else 0.0, task_completed=stacked),
        event("state_update", state="complete"),
    ]


HOLD_BEFORE_THE_RESULT = 12  # the place of "code_execution_result": the robot stage, both steps logged


class StandInServer:
    """What DemoSession asks of capx_client.CapxClient, answered by a stand-in that keeps the
    server's two facts. ``hold_at``: before the event at that place the trial waits until a
    stop is asked for, then ends the way CaP-X ends a stopped trial (state idle)."""

    base_url = "http://stand-in"

    def __init__(self, events=None, *, scene_waits: bool = True, trial_runs: bool = False, hold_at=None) -> None:
        self.script = trial_events() if events is None else events
        self.scene_waits, self.trial_runs, self.hold_at = scene_waits, trial_runs, hold_at
        self.trials: list = []  # the settings file of each trial asked for
        self.stops: list = []  # the session id of each stop asked for
        self.new_scenes = 0
        self.held = threading.Event()  # the trial has reached hold_at
        self.stop_asked = threading.Event()

    def scene_state(self, limit_s: float) -> dict:
        return {"scene_waits": self.scene_waits, "trial_runs": self.trial_runs, "frame": 1}

    def new_scene(self, limit_s: float) -> dict:
        if self.trial_runs:
            raise CapxServerError("/demo/new-scene was refused with status 409: a trial is running")
        self.new_scenes += 1
        self.scene_waits = True
        return {"status": "drawn", "frame": 2, "seconds": 1.04}

    def start_trial(self, config_path: str, limit_s: float) -> str:
        self.trials.append(config_path)
        self.scene_waits, self.trial_runs = False, True
        return SESSION_ID

    def stop_trial(self, session_id: str, limit_s: float) -> None:
        self.stops.append(session_id)
        self.stop_asked.set()

    async def events(self, session_id: str, event_limit_s: float):
        for place, item in enumerate(self.script):
            if place == self.hold_at:
                self.held.set()
                asked = await asyncio.get_running_loop().run_in_executor(None, self.stop_asked.wait, LIMIT_S)
                if not asked:
                    raise AssertionError("the held trial was not asked to stop")
                self.trial_runs = False
                yield event("state_update", state="idle")
                return
            yield item
        self.trial_runs = False


class SessionCase(unittest.TestCase):
    def session(self, server: StandInServer, ask=CALLS.__getitem__) -> DemoSession:
        session = DemoSession(server, SETTINGS, ask, request_limit_s=LIMIT_S, event_limit_s=LIMIT_S).start()
        self.addCleanup(session.close)
        return session

    def run_to_idle(self, session: DemoSession, sentence: str) -> None:
        session.submit(sentence)
        self.assertTrue(session.wait_idle(LIMIT_S), "the request did not end")

    @staticmethod
    def kinds(session: DemoSession) -> list:
        return [kind for _, kind in session.transcript]


class TheStart(SessionCase):
    def test_a_waiting_layout_is_shown_and_the_command_stage_is_under_way(self):
        server = StandInServer()
        session = self.session(server)
        self.assertEqual((session.snapshot.status, session.snapshot.stage), (demo.READY, COMMAND))
        self.assertEqual(dict(session.snapshot.took), {SCENE: None})
        self.assertEqual(server.new_scenes, 0)
        self.assertTrue(session.idle.is_set())

    def test_a_server_whose_layout_was_used_is_asked_for_a_new_one(self):
        server = StandInServer(scene_waits=False)
        session = self.session(server)
        self.assertEqual(server.new_scenes, 1)
        self.assertEqual(dict(session.snapshot.took), {SCENE: 1.04})
        self.assertEqual(session.snapshot.status, demo.READY)

    def test_a_foreign_trial_is_reported_and_a_command_starts_nothing(self):
        server = StandInServer(scene_waits=False, trial_runs=True)
        session = self.session(server)
        self.assertEqual(server.new_scenes, 0)
        self.assertNotEqual(session.snapshot.status, demo.READY)
        self.run_to_idle(session, RED_ON_GREEN)
        self.assertEqual((server.trials, session.results, self.kinds(session)[-1]), ([], [], "error"))


class OneTrial(SessionCase):
    def test_a_stack_command_runs_one_trial_through_the_stages_to_its_result(self):
        server = StandInServer()
        session = self.session(server)
        self.run_to_idle(session, RED_ON_GREEN)
        self.assertEqual(server.trials, [SETTINGS["red-on-green"]])
        snapshot = session.snapshot
        self.assertEqual((snapshot.over, snapshot.stacked, snapshot.reward, snapshot.order),
                         (COMPLETE, True, 1.0, ("red", "green")))
        self.assertEqual([state for state, _ in stage_states(snapshot, 0.0)], ["done"] * 5)
        self.assertEqual([stage for stage, _ in snapshot.took], [SCENE, COMMAND, PROGRAM, ROBOT, CHECK])
        self.assertEqual((snapshot.writer, snapshot.program), ("gpt-oss-20b", PROGRAM_TEXT))
        # The SAM 3 step was sent three times: one line, its newest text, and its picture taken once.
        self.assertEqual([(item.index, item.tool) for item in snapshot.steps], [(0, "home_pose"), (1, "SAM3 Segmentation")])
        self.assertTrue(snapshot.steps[1].text.endswith("Position: [0.1, 0.2, 0.83]"))
        self.assertEqual(snapshot.picture.size, (64, 64))
        self.assertEqual(snapshot.picture_text, "step 1: SAM 3 looked for 'red cube'")
        self.assertEqual(len(session.results), 1)
        result = session.results[0]
        self.assertEqual((result["order"], result["over"], result["stacked"], result["steps"], result["pictures"]),
                         ("red-on-green", COMPLETE, True, 2, 1))
        self.assertEqual(result["program_characters"], len(PROGRAM_TEXT))
        self.assertEqual(self.kinds(session)[:2], ["you", "call"])
        self.assertNotIn("error", self.kinds(session))

    def test_a_trial_that_does_not_stack_is_complete_and_says_not_stacked(self):
        session = self.session(StandInServer(trial_events(stacked=False)))
        self.run_to_idle(session, GREEN_ON_RED)
        self.assertEqual((session.snapshot.over, session.snapshot.stacked), (COMPLETE, False))
        self.assertEqual(session.results[0]["stacked"], False)
        self.assertEqual(self.kinds(session)[-1], "error")

    def test_a_spoken_command_takes_the_same_way(self):
        server = StandInServer()
        session = self.session(server)
        session.command_received(SimpleNamespace(call=CALLS[GREEN_ON_RED], inference_s=1.26))
        self.assertTrue(session.wait_idle(LIMIT_S))
        self.assertEqual(server.trials, [SETTINGS["green-on-red"]])
        self.assertEqual(dict(session.snapshot.took)[COMMAND], 1.26)

    def test_after_a_trial_a_stack_command_is_refused_until_a_new_scene_was_drawn(self):
        server = StandInServer()
        session = self.session(server)
        self.run_to_idle(session, RED_ON_GREEN)
        self.run_to_idle(session, GREEN_ON_RED)
        self.assertEqual((len(server.trials), len(session.results), self.kinds(session)[-1]), (1, 1, "error"))
        self.assertEqual(session.snapshot.over, COMPLETE)  # the result stays in view
        self.run_to_idle(session, "new scene")
        self.assertEqual(server.new_scenes, 1)
        self.assertEqual((session.snapshot.status, session.snapshot.stage, session.snapshot.over), (demo.READY, COMMAND, ""))
        self.run_to_idle(session, GREEN_ON_RED)
        self.assertEqual(server.trials, [SETTINGS["red-on-green"], SETTINGS["green-on-red"]])
        self.assertEqual([result["order"] for result in session.results], ["red-on-green", "green-on-red"])

    def test_the_new_scene_button_does_what_the_command_does(self):
        server = StandInServer()
        session = self.session(server)
        session.new_scene()
        self.assertTrue(session.wait_idle(LIMIT_S))
        self.assertEqual((server.new_scenes, session.snapshot.status), (1, demo.READY))

    def test_a_trial_the_server_reports_as_failed_is_shown_as_failed(self):
        events = trial_events()[:4] + [event("error", message="the program writer did not answer"),
                                       event("state_update", state="error")]
        session = self.session(StandInServer(events))
        self.run_to_idle(session, RED_ON_GREEN)
        self.assertEqual((session.snapshot.over, session.snapshot.stage), (ERROR, PROGRAM))
        self.assertIn("the program writer did not answer", session.snapshot.status)
        self.assertEqual(session.results[0]["over"], ERROR)


class ThePicturesCaption(unittest.TestCase):
    def test_a_sam3_steps_caption_names_the_step_and_what_sam3_looked_for(self):
        # The sentence is taken from the function that logs the step, so the two cannot drift apart.
        source = (WORKSHOP / "scripts" / "capx_franka_api_with_fixes.py").read_text(encoding="utf-8")
        logged = re.search(r'self\._log_step\(SAM3_STEP, f"([^"]*)"\)', source)
        self.assertTrue(logged, "the SAM 3 step's first text is not where this test looks for it in the script")
        first = logged.group(1).replace("{object_name}", "green cube")
        self.assertNotIn("{", first)
        grown = Step(10, "SAM3 Segmentation", first + "\n\nBest detection score: 0.953 (the best of 3 masks is kept)")
        self.assertEqual(demo.picture_caption(grown), "step 10: SAM 3 looked for 'green cube'")

    def test_any_other_steps_picture_is_captioned_with_its_function_and_first_line(self):
        self.assertEqual(demo.picture_caption(Step(4, "sample_grasp_pose", "Planning **grasp**\nGrasp position: 0.7")),
                         "step 4, sample_grasp_pose: Planning grasp")
        # A SAM 3 step whose first line names nothing in quotes, and a step without text.
        self.assertEqual(demo.picture_caption(Step(2, "SAM3 Segmentation", "Running SAM3")),
                         "step 2, SAM3 Segmentation: Running SAM3")
        self.assertEqual(demo.picture_caption(Step(5, "render", "")), "step 5, render")


class WhileATrialRuns(SessionCase):
    def held(self):
        server = StandInServer(hold_at=HOLD_BEFORE_THE_RESULT)
        session = self.session(server)
        session.submit(RED_ON_GREEN)
        self.assertTrue(server.held.wait(LIMIT_S), "the trial did not reach its robot stage")
        return server, session

    def test_every_command_but_stop_is_refused_and_stop_ends_the_trial(self):
        server, session = self.held()
        self.assertEqual((session.snapshot.stage, session.snapshot.over, len(session.snapshot.steps)), (ROBOT, "", 2))
        for sentence in ("new scene", GREEN_ON_RED):
            session.submit(sentence)
            self.assertEqual(self.kinds(session)[-1], "error", sentence)
        self.assertEqual((server.new_scenes, len(server.trials), server.stops), (0, 1, []))
        session.submit("stop")
        self.assertTrue(session.wait_idle(LIMIT_S), "the stopped trial did not end")
        self.assertEqual(server.stops, [SESSION_ID])
        self.assertEqual((session.snapshot.over, session.snapshot.stage), (STOPPED_RUN, ROBOT))
        self.assertEqual([state for state, _ in stage_states(session.snapshot, 0.0)],
                         ["done", "done", "done", "stopped", "pending"])
        self.assertEqual(session.results[0]["over"], STOPPED_RUN)
        # Nothing was queued: the refused commands started nothing after the trial's end.
        self.assertEqual((server.new_scenes, len(server.trials)), (0, 1))

    def test_closing_the_session_stops_the_running_trial_and_ends_the_worker(self):
        server, session = self.held()
        session.close()
        self.assertEqual(server.stops, [SESSION_ID])
        self.assertFalse(session._worker.is_alive())


class WhatStartsNothing(SessionCase):
    def test_a_stack_command_without_the_second_cube_a_sentence_that_is_no_command_and_a_silent_gemma(self):
        server = StandInServer()
        session = self.session(server)
        session.submit("stack the red cube")
        self.assertEqual(self.kinds(session)[-1], "error")
        session.submit("the red cube is small")
        self.assertEqual(self.kinds(session)[-1], "call")
        session.submit("   ")

        def silent(sentence):
            raise OSError("connection refused")

        session.ask = silent
        session.submit(RED_ON_GREEN)
        self.assertEqual(self.kinds(session)[-1], "error")
        self.assertTrue(session.idle.is_set())
        self.assertEqual((server.trials, server.new_scenes, session.results), ([], 0, []))
        self.assertEqual(session.snapshot.status, demo.READY)


class TheMicrophone(SessionCase):
    def test_its_level_its_failure_and_a_half_heard_command_reach_the_pictures_state(self):
        session = self.session(StandInServer())
        session.changed.clear()
        session.on_level(-30.0, True)
        self.assertEqual((session.voice.available, session.voice.speaking, session.voice.level), (True, True, 0.5))
        self.assertTrue(session.changed.is_set())
        session.on_level(-90.0, False)
        self.assertEqual(session.voice.level, 0.0)
        before = len(session.transcript)
        session.voice_event("early", delivery="waiting", command=commands.STACK, object="red", place="")
        self.assertEqual(len(session.transcript), before + 1)
        session.voice_event("early", delivery="command", command=commands.STACK, object="red", place="green")
        self.assertEqual(len(session.transcript), before + 1)  # a delivered command arrives as a command
        session.microphone_failed("PortAudioError: no device")
        self.assertEqual((session.voice.available, session.voice.error), (False, "PortAudioError: no device"))
        self.assertEqual(self.kinds(session)[-1], "error")


class TheStatusLines(unittest.TestCase):
    def test_the_scripts_own_status_lines_give_the_run_and_both_settings_files(self):
        script = (WORKSHOP / "scripts" / "capx_demo_server.sh").read_text(encoding="utf-8")
        up = re.search(r'echo "(up: tmux session \$session, run \$run, [^"]*)"', script)
        settings = re.search(r'echo "(settings file for a \$\{order//-/ \} trial request [^"]*)"', script)
        self.assertTrue(up and settings, "the status lines are not where this test looks for them in the script")
        run = "demo-20261212-133653"
        lines = [up.group(1).replace("$session", "capx-demo-server").replace("$run", run)]
        for order in ("red-on-green", "green-on-red"):
            lines.append(settings.group(1).replace("${order//-/ }", order.replace("-", " "))
                         .replace("$run", run).replace("$order", order))
        text = "\n".join(lines) + "\n"
        self.assertEqual(demo.RUN_LINE.search(text).group(1), run)
        self.assertEqual(demo.settings_files(text), {
            order: f"/ryzers/cap-x/outputs/run-logs/{run}-settings-{order}.yaml" for order in ("red-on-green", "green-on-red")})
        self.assertEqual(demo.order_name("green", "red"), "green-on-red")
        self.assertEqual(demo.settings_files("not up (no tmux session capx-demo-server)\n"), {})

    def test_the_exit_status_for_a_server_that_is_still_starting_is_the_scripts(self):
        script = (WORKSHOP / "scripts" / "capx_demo_server.sh").read_text(encoding="utf-8")
        status = script[script.index("\nstatus)\n"):]
        starting = re.search(r'echo "starting: [^\n]*\n\s*exit (\d+)\n', status)
        self.assertTrue(starting, 'the "starting" answer is not where this test looks for it in the script')
        self.assertEqual(int(starting.group(1)), demo.STATUS_STARTING)


UP = "up: tmux session capx-demo-server, run demo-stand-in, logs runs/demo-stand-in/\n"


class StackWithAStandInScript(demo.DemoStack):
    """A DemoStack whose server script is a list of prepared answers per word. ``parts`` stands
    in for the start of everything after the server (Gemma, the session, the camera reader)."""

    def __init__(self, answers: dict, parts=None) -> None:
        folder = tempfile.mkdtemp()
        super().__init__(log_dir=folder)
        self.folder, self.answers, self.words, self.parts = folder, {word: list(given) for word, given in answers.items()}, [], parts

    def _server(self, word, log_name=None):
        self.words.append(word)
        code, text = self.answers[word].pop(0)
        return subprocess.CompletedProcess([word], code, stdout=text, stderr="")

    def _start_parts(self, say) -> None:
        self.parts(self, say)


class TheStacksServer(unittest.TestCase):
    def stack(self, answers: dict, parts=None) -> StackWithAStandInScript:
        stack = StackWithAStandInScript(answers, parts)
        self.addCleanup(shutil.rmtree, stack.folder, True)
        return stack

    def test_a_server_that_is_up_is_used_and_one_that_is_not_up_is_started(self):
        stack = self.stack({"status": [(0, UP)]})
        self.assertEqual((stack._server_ready(lambda line: None), stack.words, stack.server_up), (UP, ["status"], True))
        stack = self.stack({"status": [(1, "not up\n"), (0, UP)], "start": [(0, "")]})
        self.assertEqual((stack._server_ready(lambda line: None), stack.words), (UP, ["status", "start", "status"]))

    def test_a_server_that_is_still_starting_is_waited_for_and_not_taken_for_ready(self):
        # As after a kernel that was restarted in the middle of its start cell.
        stack = self.stack({"status": [(demo.STATUS_STARTING, "starting: ...\n"), (0, UP)], "wait-ready": [(0, "")]})
        self.assertEqual((stack._server_ready(lambda line: None), stack.words), (UP, ["status", "wait-ready", "status"]))

    def test_a_wait_or_a_start_that_fails_is_a_setup_failure_and_the_stack_still_stops_the_container(self):
        for word, first in (("wait-ready", demo.STATUS_STARTING), ("start", 1)):
            stack = self.stack({"status": [(first, "")], word: [(4, "")], "stop": [(0, "")]})
            with self.assertRaises(demo.SetupFailure):
                stack._server_ready(lambda line: None)
            self.assertTrue(stack.server_up, word)
            self.assertEqual(stack.close(), ["the demo's server stopped"])
            self.assertEqual(stack.words, ["status", word, "stop"])

    def test_a_start_that_fails_after_its_first_parts_stops_them_before_the_error_goes_on(self):
        closed = []

        def parts(stack, say):
            # As on 12 December 2026: the server is up, Gemma's server is started, the camera refuses.
            stack.server_up = True
            stack.gemma = SimpleNamespace(close=lambda: closed.append("Gemma"))
            raise ConnectionRefusedError("[Errno 111] Connection refused")

        stack = self.stack({"stop": [(0, "")]}, parts)
        with self.assertRaises(ConnectionRefusedError):
            stack.start(lambda line: None)
        self.assertEqual((closed, stack.words, stack.gemma, stack.server_up), (["Gemma"], ["stop"], None, False))

    def test_a_start_that_succeeds_stops_nothing_and_a_stop_that_fails_is_raised_with_what_was_stopped(self):
        stack = self.stack({"stop": [(4, "")]}, lambda stack, say: setattr(stack, "server_up", True))
        self.assertIs(stack.start(lambda line: None), stack)
        self.assertEqual(stack.words, [])
        stack.gemma = SimpleNamespace(close=lambda: None)
        with self.assertRaises(demo.StopFailure) as failure:
            stack.close()
        self.assertEqual(str(failure.exception), "Gemma's server stopped; scripts/capx_demo_server.sh stop ended with "
                         f"status 4; its output: {Path(stack.folder) / 'demo-server-stop.log'}")
        self.assertEqual((stack.words, stack.server_up), (["stop"], False))

    def test_gemmas_server_is_asked_for_in_a_session_of_its_own_and_to_end_with_this_process(self):
        """The real start of the parts, with the server script's prepared answers, up to Gemma's
        server; a stand-in takes what the server is asked for and starts nothing. (On
        12 December 2026 a kernel was restarted with the demo up; Gemma's server stayed and the
        new kernel's start was refused beside it.)"""
        asked = []

        class StartsNothing:
            def __init__(self, model, log_path, **how):
                asked.append(how)

            def start(self):
                raise demo.SetupFailure("the stand-in starts nothing")

        status = UP + "".join(f"settings file for a {order} trial request (its path in the container): "
                              f"/c/{order.replace(' ', '-')}.yaml\n" for order in ("red on green", "green on red"))
        stack = self.stack({"status": [(0, status)], "stop": [(0, "")]}, demo.DemoStack._start_parts)
        with mock.patch.object(flm_server, "FlmServer", StartsNothing):
            with self.assertRaisesRegex(demo.SetupFailure, "the stand-in starts nothing"):
                stack.start(lambda line: None)
        self.assertEqual(asked, [{"own_session": True, "ends_with_starter": True}])
        self.assertEqual(stack.words, ["status", "stop"])


if __name__ == "__main__":
    unittest.main()
