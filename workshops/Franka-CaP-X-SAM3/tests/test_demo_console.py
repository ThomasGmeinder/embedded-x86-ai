"""Tests of src/franka_capx_sam3/demo_console.py, the live demo's one picture.
Pure functions: no server, no model, no thread.

They prove:
- the stage strip: for a snapshot of the run, each of the five stages is done
  (with its seconds), under way (its seconds counting from the clock given),
  failed, stopped or still to come, and the line of its box says so;
- a step's line is its number, the function and the newest line it logged;
- the program pane shows the newest lines and says how many it leaves out, and
  the writer's thinking while there is no program text yet;
- the voice line for each state of the microphone;
- the composed picture has the fixed size, the camera's frame fills the first
  tile and the picture a step logged fills the second, and it comes out as a
  JPEG;
- the live tile's caption says that its picture is for the person who watches
  and is not the robot's camera, the tile beside it is announced as the
  robot's camera, and both captions fit the tile's width uncut;
- the picture a step logged is shown as it was logged while the run is under
  way; once the run is over (complete, failed or stopped) it is darkened and
  its caption says "earlier", and the logged picture itself is not changed.

Run: python3 -m unittest discover -s workshops/Franka-CaP-X-SAM3/tests -v
"""

import io
import sys
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

WORKSHOP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSHOP / "src"))

from franka_capx_sam3 import demo_console as console  # noqa: E402
from franka_capx_sam3.demo_console import (  # noqa: E402
    CHECK, COMMAND, COMPLETE, ERROR, PROGRAM, ROBOT, SCENE, STOPPED_RUN,
    CameraView, Snapshot, Step, VoiceLevel, compose, jpeg, live_caption, program_lines, stage_line, stage_states,
    step_line, step_picture, voice_state,
)


class TheStageStrip(unittest.TestCase):
    def test_before_a_command_the_scene_is_done_and_the_command_is_waited_for(self):
        snapshot = Snapshot(status="ready", stage=COMMAND, began=100.0, took=((SCENE, 1.0),))
        self.assertEqual(stage_states(snapshot, 103.5),
                         (("done", 1.0), ("active", 3.5), ("pending", None), ("pending", None), ("pending", None)))
        self.assertEqual(stage_line(snapshot, SCENE, "done", 1.0)[0], "done in 1.0 s")
        self.assertEqual(stage_line(snapshot, COMMAND, "active", 3.5)[0], "waiting for your command")
        self.assertEqual(stage_line(snapshot, PROGRAM, "pending", None)[0], "to come")

    def test_a_scene_whose_time_was_not_measured_is_done_without_seconds(self):
        snapshot = Snapshot(status="ready", stage=COMMAND, began=0.0, took=((SCENE, None),))
        self.assertEqual(stage_states(snapshot, 1.0)[0], ("done", None))
        self.assertEqual(stage_line(snapshot, SCENE, "done", None)[0], "done")

    def test_while_the_robot_runs_its_seconds_count_and_the_command_box_says_the_order(self):
        snapshot = Snapshot(status="running", stage=ROBOT, began=50.0, order=("green", "red"),
                            took=((SCENE, 1.0), (COMMAND, 1.7), (PROGRAM, 18.1)))
        states = stage_states(snapshot, 53.4)
        self.assertEqual([state for state, _ in states], ["done", "done", "done", "active", "pending"])
        self.assertAlmostEqual(states[3][1], 3.4)
        self.assertEqual(stage_line(snapshot, ROBOT, *states[3])[0], "now: 3 s")
        self.assertEqual(stage_line(snapshot, COMMAND, *states[1])[0], "green on red  (1.7 s)")

    def test_a_finished_run_shows_the_verdict_in_the_check_box(self):
        took = ((SCENE, 1.0), (COMMAND, 1.7), (PROGRAM, 18.1), (ROBOT, 13.4), (CHECK, 0.3))
        for stacked, words in ((True, "STACKED"), (False, "NOT stacked")):
            snapshot = Snapshot(status="x", stage=CHECK, began=0.0, took=took, over=COMPLETE, order=("red", "green"),
                                stacked=stacked)
            states = stage_states(snapshot, 99.0)
            self.assertEqual([state for state, _ in states], ["done"] * 5)
            self.assertEqual(stage_line(snapshot, CHECK, *states[4])[0], words)

    def test_a_run_that_failed_or_was_stopped_marks_the_stage_it_ended_in(self):
        took = ((SCENE, 1.0), (COMMAND, 1.7))
        failed = Snapshot(status="x", stage=PROGRAM, began=0.0, took=took, over=ERROR, order=("red", "green"))
        self.assertEqual([state for state, _ in stage_states(failed, 9.0)],
                         ["done", "done", "failed", "pending", "pending"])
        self.assertEqual(stage_line(failed, PROGRAM, "failed", None)[0], "failed")
        stopped = Snapshot(status="x", stage=ROBOT, began=0.0, took=took + ((PROGRAM, 18.0),), over=STOPPED_RUN,
                           order=("red", "green"))
        self.assertEqual([state for state, _ in stage_states(stopped, 9.0)],
                         ["done", "done", "done", "stopped", "pending"])
        self.assertEqual(stage_line(stopped, ROBOT, "stopped", None)[0], "stopped")


class TheTextPanes(unittest.TestCase):
    def test_a_steps_line_is_its_number_the_function_and_the_newest_line_it_logged(self):
        step = Step(3, "SAM3 Segmentation", "Running **SAM3** for 'green cube'\n\nBest detection score: 0.953\n")
        self.assertEqual(step_line(step), " 3  SAM3 Segmentation: Best detection score: 0.953")
        self.assertEqual(step_line(Step(12, "home_pose", "")), "12  home_pose")

    def test_the_program_pane_shows_the_newest_lines_and_counts_the_hidden_ones(self):
        snapshot = Snapshot(status="x", program="a = 1\nb = 2\nc = 3\nd = 4\ne = 5")
        lines, hidden = program_lines(snapshot, 3)
        self.assertEqual(([text for text, _ in lines], hidden), (["c = 3", "d = 4", "e = 5"], 2))
        lines, hidden = program_lines(snapshot, 10)
        self.assertEqual((len(lines), hidden), (5, 0))

    def test_the_program_pane_shows_the_writers_thinking_until_program_text_comes(self):
        thinking, hidden = program_lines(Snapshot(status="x", thinking="the red cube is the smaller one " * 5), 10)
        self.assertGreater(len(thinking), 1)
        self.assertTrue(all(colour == console.DIM for _, colour in thinking))
        self.assertEqual(program_lines(Snapshot(status="x"), 10), ([], 0))

    def test_the_voice_line_for_each_state_of_the_microphone(self):
        now = 100.0
        self.assertEqual(voice_state(VoiceLevel(), now)[0], "no microphone; type a command")
        self.assertEqual(voice_state(VoiceLevel(error="PortAudioError: none"), now)[0], "no microphone: PortAudioError: none")
        self.assertEqual(voice_state(VoiceLevel(available=True, time=now - 0.1), now)[0], "listening")
        self.assertEqual(voice_state(VoiceLevel(available=True, speaking=True, time=now - 0.1), now)[0], "hearing you")
        late = now - console.SILENT_AFTER_S - 0.1
        self.assertEqual(voice_state(VoiceLevel(available=True, time=late), now)[0], "no microphone signal")
        self.assertEqual(voice_state(VoiceLevel(available=True, time=now), now, stopped=True)[0], console.STOPPED)


class TheComposedPicture(unittest.TestCase):
    RED, BLUE = (220, 20, 20), (20, 20, 220)

    def middle_of_tile(self, picture: Image.Image, tile: int) -> tuple:
        return picture.getpixel((tile * console.TILE + console.TILE // 2,
                                 console.STRIP_H + console.CAPTION_H + console.TILE // 2))

    def test_the_camera_fills_the_first_tile_and_the_steps_picture_the_second(self):
        snapshot = Snapshot(status="running", stage=ROBOT, began=1.0, order=("green", "red"),
                            took=((SCENE, 1.0), (COMMAND, 1.7), (PROGRAM, 18.1)), program="home_pose()",
                            steps=(Step(0, "home_pose", "Moving"), Step(1, "SAM3 Segmentation", "score 0.9")),
                            picture=Image.new("RGB", (512, 512), self.BLUE), picture_text="step 1, SAM3 Segmentation")
        picture = compose(snapshot, (("you: put the green cube on the red cube", "you"),),
                          VoiceLevel(available=True, level=0.5, time=2.0), 2.0,
                          CameraView(number=7, picture=Image.new("RGB", (512, 512), self.RED)))
        self.assertEqual(picture.size, console.FRAME_SIZE)
        self.assertEqual(self.middle_of_tile(picture, 0), self.RED)
        self.assertEqual(self.middle_of_tile(picture, 1), self.BLUE)

    CAPTION = "step 10: SAM 3 looked for 'red cube'"

    def test_while_the_run_is_under_way_the_steps_picture_is_shown_as_it_was_logged(self):
        logged = Image.new("RGB", (512, 512), self.BLUE)
        snapshot = Snapshot(status="running", stage=ROBOT, picture=logged, picture_text=self.CAPTION)
        self.assertEqual(step_picture(snapshot), (self.CAPTION, logged, console.CYAN))
        # Before any step logged a picture: no picture, and the caption says what will be shown.
        caption, shown, _ = step_picture(Snapshot(status="running", stage=PROGRAM))
        self.assertEqual((caption, shown), ("ROBOT'S CAMERA: what SAM 3 gets, with its mask", None))

    def test_the_live_tile_says_that_its_picture_is_for_the_watcher_and_not_the_robots_camera(self):
        self.assertEqual(live_caption(CameraView(number=7)),
                         ("LIVE view for you (not the robot's camera), frame 7", "no live picture yet", console.TEXT))
        self.assertEqual(live_caption(CameraView(number=7, error="the server ended the camera stream")),
                         ("LIVE view for you: ended (the server ended the camera stream)", "no live picture",
                          console.RED))
        # Both tiles' standing captions fit the tile uncut, the live one up to a five-digit frame number.
        draw, room = ImageDraw.Draw(Image.new("RGB", (8, 8))), console.TILE - 16
        for caption in (live_caption(CameraView(number=99999))[0], step_picture(Snapshot(status="x"))[0]):
            self.assertLessEqual(draw.textlength(caption, font=console.SMALL), room, caption)
            self.assertEqual(console._fit(draw, caption, console.SMALL, room), caption)

    def test_once_the_run_is_over_the_steps_picture_is_darkened_and_called_earlier(self):
        logged = Image.new("RGB", (512, 512), self.BLUE)
        darker = tuple(round(value * console.PAST_BRIGHTNESS) for value in self.BLUE)
        self.assertLess(sum(darker), sum(self.BLUE) / 2)
        for over, stage in ((COMPLETE, CHECK), (ERROR, ROBOT), (STOPPED_RUN, ROBOT)):
            snapshot = Snapshot(status="x", stage=stage, over=over, picture=logged, picture_text=self.CAPTION)
            caption, shown, colour = step_picture(snapshot)
            self.assertEqual((caption, colour), ("earlier, at " + self.CAPTION, console.DIM), over)
            self.assertEqual(shown.getpixel((256, 256)), darker, over)
            # The picture that was logged is not changed: the snapshot's fields are shared.
            self.assertEqual(logged.getpixel((256, 256)), self.BLUE, over)
            self.assertEqual(self.middle_of_tile(compose(snapshot, (), VoiceLevel(), 0.0), 1), darker, over)

    def test_without_pictures_both_tiles_are_placeholders_and_the_size_is_the_same(self):
        for camera, stopped in ((CameraView(), False), (CameraView(error="the server ended the camera stream"), False),
                                (CameraView(), True)):
            picture = compose(Snapshot(status="starting"), (), VoiceLevel(), 0.0, camera, stopped=stopped)
            self.assertEqual(picture.size, console.FRAME_SIZE)
            self.assertEqual(self.middle_of_tile(picture, 1), console.PLACEHOLDER)

    def test_the_picture_goes_out_as_a_jpeg(self):
        data = jpeg(compose(Snapshot(status="starting"), (), VoiceLevel(), 0.0))
        self.assertEqual(data[:2], b"\xff\xd8")
        self.assertEqual(Image.open(io.BytesIO(data)).size, console.FRAME_SIZE)


if __name__ == "__main__":
    unittest.main()
