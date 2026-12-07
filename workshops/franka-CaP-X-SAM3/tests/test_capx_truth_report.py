"""Tests of scripts/capx_truth_report.py and of the program that the run kind
measure-truth executes (scripts/capx_stack_check_config.py), with a small
made-up world in place of CaP-X and the simulator. They prove:
- the truth program runs to its end with the names CaP-X gives a program
  (env and the six functions) and prints one truth line per step, nine in all;
- a truth line holds the simulator's state, turned into the frame of the
  robot's base (the made-up base stands elsewhere and is turned a quarter),
  not what the observation holds: before the arm's first move the made-up
  observation has the cubes 10 mm too high, as CaP-X's has;
- the reader finds the trials in a log that also holds other lines, takes
  nothing from CaP-X's repeat of the output at the log's end, and prints for
  each trial the differences worked out by hand below, for a trial that
  stacks the cube and for one in which the "green cube" is found at the hand;
- a trial whose log ends early is shown as unfinished with the last step it
  reached, and a log with a doubled, unknown or differently formed truth line
  is refused;
- the geometric helpers are right for a gripper that points straight down,
  sideways, and 30 degrees off.

The made-up world, in the frame of the robot's base: the red cube's center is
at (0.50, 0.10, -0.08), the green cube's at (0.60, -0.05, -0.075). "SAM 3"
returns the green center off by (+4, -3, -2) mm with sides 70 x 60 x 50 mm,
the red center off by (+3, +4, -6) mm with sides 60 x 50 x 40 mm. The grasp
point is (-2, +1, -10) mm from the red center, straight down. The gripper
carries the red cube when it closes within 30 mm of it; a released cube comes
to rest 45 mm above the green center when it is within 30 mm of it sideways,
else at its table height. While the gripper holds the red cube, "SAM 3"
returns the green center off by (+2, +1, -9) mm, or, in the fooled trial, the
place of the gripper body.

Run: python3 -m unittest discover -s workshops/franka-CaP-X-SAM3/tests -v
"""

import contextlib
import io
import os
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import capx_stack_check_config as check  # noqa: E402
import capx_truth_report as truth_report  # noqa: E402
from test_capx_stack_check_config import BASE, ORACLE  # noqa: E402

DOWN = np.array([0.0, 0.0, 1.0, 0.0])
# A gripper turned from straight down by 30 degrees about x: it points in (0, 0.5, -0.866).
TILTED = np.array([0.0, 0.0, np.cos(np.radians(15)), np.sin(np.radians(15))])
RED_START = np.array([0.50, 0.10, -0.08])
GREEN = np.array([0.60, -0.05, -0.075])
GREEN_SEEN_OFF = np.array([0.004, -0.003, -0.002])
GREEN_SEEN_OFF_AGAIN = np.array([0.002, 0.001, -0.009])
RED_SEEN_OFF = np.array([0.003, 0.004, -0.006])
GRASP_OFF = np.array([-0.002, 0.001, -0.010])
NOT_SETTLED = np.array([0.0, 0.0, 0.010])     # how far the observation has the cubes too high before the first move
HOME = np.array([0.3, 0.0, 0.4])

# The made-up robot base in the simulator's own frame: it stands at BASE_AT and is turned a quarter about z.
BASE_AT = np.array([-0.56, 0.0, 0.912])
BASE_QUARTER = np.array([np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5)])
BASE_TURN = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
BASE_BODY, GRIPPER_BODY, RED_BODY, GREEN_BODY, FINGER_JOINT = 0, 1, 2, 3, 7


def quaternion_product(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


class World:
    """The made-up simulator and the six functions CaP-X gives a program.
    Its state is kept in the frame of the robot's base; what stands in for
    the simulator's data gives it in the simulator's own frame."""

    def __init__(self, fooled: bool = False):
        self.fooled = fooled
        self.red, self.green = RED_START.copy(), GREEN.copy()
        self.gripper, self.pointing = HOME.copy(), DOWN.copy()
        self.opening, self.holding, self.green_calls = 1.0, False, 0
        self.observation_refreshed = False        # the arm has not moved yet
        # What CaP-X's env has (capx/envs/simulators/robosuite_base.py:79-81, robosuite_cubes.py:87-101).
        self.base_link_idx, self.gripper_link_idx, self.gripper_metric_length = BASE_BODY, GRIPPER_BODY, 0.04
        world = self

        class Data:
            @property
            def xpos(self):
                return np.array([BASE_AT] + [BASE_AT + BASE_TURN @ p for p in (world.gripper, world.red, world.green)])

            body_xpos = xpos

            @property
            def xquat(self):
                return np.array([BASE_QUARTER, quaternion_product(BASE_QUARTER, world.pointing),
                                 BASE_QUARTER, BASE_QUARTER])

            @property
            def qpos(self):
                return np.array([0.0] * FINGER_JOINT + [world.opening * 0.04, world.opening * 0.04])

        robot = types.SimpleNamespace(arms=["right"], _ref_gripper_joint_pos_indexes={"right": [FINGER_JOINT, FINGER_JOINT + 1]})
        self.robosuite_env = types.SimpleNamespace(sim=types.SimpleNamespace(data=Data()), robots=[robot],
                                                   cubeA_body_id=RED_BODY, cubeB_body_id=GREEN_BODY)

    # --- what CaP-X calls env
    def get_observation(self):
        late = np.zeros(3) if self.observation_refreshed else NOT_SETTLED
        return {"cube_poses": {"primary": np.concatenate([self.red + late, [1, 0, 0, 0]]).astype(np.float32),
                               "secondary": np.concatenate([self.green + late, [1, 0, 0, 0]]).astype(np.float32)}}

    def task_completed(self):
        return bool(not self.holding and np.linalg.norm(self.red[:2] - self.green[:2]) < 0.03
                    and self.red[2] > self.green[2] + 0.02)

    # --- the functions, printing what CaP-X's print (control.py:271-277 and :411-415)
    def get_object_pose(self, name, return_bbox_extent=False):
        if name == "green cube":
            self.green_calls += 1
            if self.green_calls == 2:
                position = self.gripper.copy() if self.fooled else self.green + GREEN_SEEN_OFF_AGAIN
            else:
                position = self.green + GREEN_SEEN_OFF
            extent = np.array([0.07, 0.06, 0.05])
        else:
            position, extent = self.red + RED_SEEN_OFF, np.array([0.06, 0.05, 0.04])
        quaternion = np.array([-0.2418438, 0.694766, 0.46549288, -0.4920652])
        print(f"Object position for {name}: {position}")
        print(f"Object quaternion wxyz for {name}: {quaternion}")
        if return_bbox_extent:
            print(f"Object extent for {name}: {extent}")
            return position, quaternion, extent
        return position, quaternion, None

    def sample_grasp_pose(self, name):
        position = self.red + GRASP_OFF
        print(f"Grasp sample position for {name}: {position}")
        print(f"Grasp sample quaternion wxyz for {name}: {DOWN}")
        return position, DOWN.copy()

    def goto_pose(self, position, quaternion_wxyz, z_approach=0.0):
        target = np.asarray(position, dtype=float)
        if self.holding:
            self.red = self.red + (target - self.gripper)
        self.gripper, self.observation_refreshed = target.copy(), True

    def close_gripper(self):
        self.holding = bool(np.linalg.norm(self.gripper - self.red) < 0.03)
        self.opening, self.observation_refreshed = (0.5 if self.holding else 0.0), True

    def open_gripper(self):
        self.holding, self.opening, self.observation_refreshed = False, 1.0, True
        on_green = np.linalg.norm(self.red[:2] - self.green[:2]) < 0.03
        self.red[2] = self.green[2] + 0.045 if on_green else RED_START[2]

    def home_pose(self):
        self.gripper, self.observation_refreshed = HOME.copy(), True

    def names(self):
        return {"env": self, "get_object_pose": self.get_object_pose, "sample_grasp_pose": self.sample_grasp_pose,
                "goto_pose": self.goto_pose, "close_gripper": self.close_gripper, "open_gripper": self.open_gripper,
                "home_pose": self.home_pose}


def truth_program() -> str:
    return check.fixed_program_config(BASE, check.truth_code_of(ORACLE), "measure-truth")["env"]["cfg"]["oracle_code"]


def printed_by(program: str, world: World) -> str:
    names = world.names()
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        # CaP-X runs a program with one dictionary for all names (capx/envs/tasks/base.py:174).
        exec(compile(program, "program", "exec"), names, names)
    return output.getvalue()


def run_trial(fooled: bool) -> str:
    """What one trial of the truth program prints in the made-up world."""
    return printed_by(truth_program(), World(fooled))


def one_truth_line(world: World, stage: str = "closed") -> dict:
    """The truth line of a world as it stands, read by the reader."""
    printed = printed_by(check.TRUTH_HELPER + check.truth_line(stage) + "\n", world)
    return truth_report.read_trials(printed.splitlines())[0].truth[stage]


def trial_end_lines(number: int, completed: bool) -> str:
    folder = f"trial_{number:02d}_sandboxrc_0_reward_{1.0 if completed else 0.0:.3f}_taskcompleted_{int(completed)}"
    return ("Code block 1 done\n"
            f"Saved interaction video to outputs/oracle/franka_cube_stack_position_measure_truth/{folder}/video_combined.mp4 (52 frames)\n"
            f"Trial {number} took 17.{number}0 seconds\n")


def made_up_log() -> str:
    """Two trials as a run's container.log holds them: lines of the servers
    between the program's lines, line ends of a terminal, and after the last
    trial CaP-X's repeat of every trial's program and output."""
    server_line = '\x1b[32mINFO\x1b[0m:     127.0.0.1:47784 - "\x1b[1mPOST /segment HTTP/1.1\x1b[0m" \x1b[32m200 OK\x1b[0m\n'
    first, second = run_trial(fooled=False), run_trial(fooled=True)
    live = ""
    for number, printed, completed in ((1, first, True), (2, second, False)):
        live += "".join(server_line + line + "\n" for line in printed.splitlines()) + trial_end_lines(number, completed)
    repeat = ""
    for printed in (first, second):
        repeat += ("-" * 100 + "\nGenerated program:\n# Code block 0\n" + truth_program()
                   + "\n\nEnvironment response:\n  Sandbox failed: 0\n  Stdout: " + printed + "\n  Stderr: \n  Reward: 1.0\n")
    return (live + "\n" + repeat).replace("\n", "\r\n")


def column(report: str, trial: int) -> dict:
    """The cells of one trial's column of a report, by row label."""
    cells = {}
    for line in report.splitlines():
        parts = [part.strip() for part in line.split(" | ")]
        if len(parts) > trial:
            cells[parts[0]] = parts[trial]
    return cells


class TruthLineTest(unittest.TestCase):
    def test_the_truth_program_runs_to_its_end_and_prints_one_truth_line_per_step(self):
        printed = run_trial(fooled=False)
        truth_lines = [line for line in printed.splitlines() if line.startswith(check.TRUTH_MARK + " ")]
        self.assertEqual([line.split()[1] for line in truth_lines],
                         [stage for _, stage in check.TRUTH_STAGES] + [check.TRUTH_END_STAGE])
        self.assertEqual(len(truth_lines), 9)
        for line in truth_lines:
            self.assertRegex(line, truth_report.TRUTH_LINE)
        # The last line follows the check line and says completed; in the fooled trial it says not completed.
        self.assertTrue(printed.splitlines()[-2].startswith(check.CHECK_MARK))
        self.assertIn("| completed 1 |", truth_lines[-1])
        self.assertIn("| completed 0 |", run_trial(fooled=True).splitlines()[-1])

    def test_a_truth_line_holds_the_simulators_state_in_the_frame_of_the_robots_base(self):
        world = World()
        line = one_truth_line(world, "grasp-chosen")
        # The world's own frame is elsewhere and turned; the line gives the places as the base sees them.
        np.testing.assert_allclose(world.robosuite_env.sim.data.body_xpos[RED_BODY], (-0.66, 0.5, 0.832), atol=1e-12)
        np.testing.assert_allclose(line["red"], RED_START, atol=1e-9)
        np.testing.assert_allclose(line["green"], GREEN, atol=1e-9)
        np.testing.assert_allclose(line["gripper"], HOME, atol=1e-9)
        np.testing.assert_allclose(line["axis"], (0.0, 0.0, -1.0), atol=1e-9)
        self.assertEqual((line["opening"], line["completed"]), (1.0, False))
        # Before the arm's first move the observation has the cubes 10 mm higher than they are; the line shows both.
        np.testing.assert_allclose(line["stored_red"], RED_START + NOT_SETTLED, atol=1e-6)
        np.testing.assert_allclose(line["stored_green"], GREEN + NOT_SETTLED, atol=1e-6)
        world.goto_pose(HOME, DOWN)
        np.testing.assert_allclose(one_truth_line(world)["stored_red"], RED_START, atol=1e-6)

    def test_a_truth_line_follows_the_gripper_and_its_direction(self):
        world = World()
        world.gripper, world.pointing, world.opening = np.array([0.45, -0.02, 0.01]), TILTED, 0.365
        line = one_truth_line(world)
        np.testing.assert_allclose(line["gripper"], (0.45, -0.02, 0.01), atol=1e-9)
        np.testing.assert_allclose(line["axis"], (0.0, 0.5, -np.sqrt(0.75)), atol=1e-4)
        self.assertEqual(line["opening"], 0.365)
        # The same direction as the reader works out for a grasp with that orientation.
        self.assertAlmostEqual(truth_report.angle_degrees(line["axis"], truth_report.own_axis(TILTED)), 0.0, places=1)


class ReadTrialsTest(unittest.TestCase):
    def test_two_trials_are_read_and_the_repeat_at_the_logs_end_is_left_out(self):
        log = made_up_log()
        self.assertEqual(log.count("TRUTH end "), 4)          # two live, two in CaP-X's repeat
        trials = truth_report.read_trials(io.StringIO(log, newline=""))
        self.assertEqual([(trial.number, trial.seconds) for trial in trials], [(1, 17.10), (2, 17.20)])
        for trial in trials:
            self.assertEqual(list(trial.truth), list(truth_report.STAGES))
            self.assertEqual(trial.extent, {"green cube": (0.07, 0.06, 0.05), "red cube": (0.06, 0.05, 0.04)})
            self.assertEqual(trial.grasp_quaternion, (0.0, 0.0, 1.0, 0.0))
            self.assertIs(trial.capx_program_ran, True)
            # What "SAM 3" printed is filed under the step whose truth line follows it.
            self.assertEqual({step: sorted(seen) for step, seen in trial.seen.items() if seen},
                             {"grasp-chosen": ["green cube", "red cube"], "green-again": ["green cube"],
                              "end": ["green cube", "red cube"]})
        self.assertEqual([(trial.verdict, trial.capx_completed) for trial in trials],
                         [("STACKED", True), ("NOT STACKED", False)])

    def test_a_log_that_ends_in_the_middle_of_a_trial_gives_an_unfinished_trial(self):
        lines = run_trial(fooled=False).splitlines()
        cut = next(i for i, line in enumerate(lines) if line.startswith("TRUTH lifted ")) + 1
        trials = truth_report.read_trials(lines[:cut])
        self.assertEqual(len(trials), 1)
        self.assertIsNone(trials[0].number)
        report = truth_report.report(trials)
        cells = column(report, 1)
        self.assertEqual(report.splitlines()[0].split(" | ")[1].strip(), "unfinished")
        self.assertEqual(cells["last step with a truth line"], "lifted")
        self.assertEqual(cells["red cube rise at the lift, mm (program: 200)"], "200")
        # Nothing is said about steps the log does not hold.
        for label in ("red from green, end: sideways / up, mm", "simulator at the end: task completed",
                      "CaP-X: task completed", "position check's verdict", "placing height set above green center, mm"):
            self.assertEqual(cells[label], "-", label)

    def test_a_doubled_unknown_or_differently_formed_truth_line_is_refused(self):
        line = ("TRUTH closed | red 0.5 0.1 -0.08 | green 0.6 -0.05 -0.075 | gripper 0.498 0.101 -0.09 | axis 0.0 0.0 -1.0 "
                "| opening 0.5 | completed 0 | stored red 0.5 0.1 -0.08 | stored green 0.6 -0.05 -0.075")
        self.assertEqual(len(truth_report.read_trials([line])), 1)
        with self.assertRaises(ValueError):
            truth_report.read_trials([line, line])
        with self.assertRaises(ValueError):
            truth_report.read_trials([line.replace("closed", "no-such-step")])
        with self.assertRaises(ValueError):     # a position with two numbers
            truth_report.read_trials([line.replace("| red 0.5 0.1 -0.08 |", "| red 0.5 0.1 |")])
        # The line of the first run of this kind (5 December 2026, 23:25), whose helper read CaP-X's observation.
        with self.assertRaises(ValueError):
            truth_report.read_trials(["TRUTH closed | red 0.6103 -0.0749 -0.1037 | green 0.6613 -0.1212 -0.0973 "
                                      "| hand 0.6357 -0.0372 0.0042 -0.1491 -0.1698 0.9662 -0.1244 | gripper 0.365 | completed 0"])

    def test_numbers_in_exponent_form_are_read(self):
        # As CaP-X printed one position on 4 December 2026 (runs/capx-position-measure-20261204-223325).
        trials = truth_report.read_trials(["Object position for green cube: [ 7.04173810e-01 -6.32728376e-04 -9.44368998e-02]",
                                           "Object extent for green cube: [0.0694761  0.07946969 0.05674499]",
                                           "Trial 3 took 18.10 seconds"])
        self.assertEqual(trials[0].extent["green cube"], (0.0694761, 0.07946969, 0.05674499))
        self.assertEqual(truth_report.numbers(" 7.04173810e-01 -6.32728376e-04 -9.44368998e-02", 3),
                         (0.70417381, -0.000632728376, -0.0944368998))


class ReportTest(unittest.TestCase):
    def setUp(self):
        self.report = truth_report.report(truth_report.read_trials(io.StringIO(made_up_log(), newline="")))

    def test_the_trial_that_stacks_the_cube(self):
        self.assertEqual(column(self.report, 1), {
            "": "trial 1",
            "observation's green center from the true one, start: sideways / up, mm": "0/+10",
            "observation's red center from the true one, start: sideways / up, mm": "0/+10",
            "measured green center, start: sideways / up, mm": "5/-2",          # hypot(4, 3)
            "measured red center, start: sideways / up, mm": "5/-6",            # hypot(3, 4)
            "measured green cube sides, mm": "70x60x50",
            "measured red cube sides, mm": "60x50x40",
            "grasp point from red center: sideways / up, mm": "2/-10",       # hypot(2, 1) = 2.2
            "grasp tilt against straight down, degrees": "0.0",
            "gripper body from grasp point on arrival: sideways / up, mm": "0/+0",
            "gripper direction from the grasp's on arrival, degrees": "0.0",
            "gripper body from red center, gripper closed: sideways / up, mm": "2/-10",
            "first finger after closing (1 open, 0 shut)": "0.50",
            "red cube pushed until the gripper closed, mm": "0",
            "red cube rise at the lift, mm (program: 200)": "200",
            "measured green center, red cube in hand: sideways / up, mm": "2/-9",
            "green cube pushed before placing, mm": "0",
            # -9 mm, plus half of 50 mm, plus half of 40 mm
            "placing height set above green center, mm": "36",
            # the gripper is at (+2, +1, +36) from the green center, the red center (+2, -1, +10) from the gripper
            "red from green, hand at the place: sideways / up, mm": "4/+46",
            "red from green, gripper opened: sideways / up, mm": "4/+45",
            "red from green, hand moved up: sideways / up, mm": "4/+45",
            "red from green, end: sideways / up, mm": "4/+45",
            "measured green center, end: sideways / up, mm": "5/-2",
            "measured red center, end: sideways / up, mm": "5/-6",
            "position check's verdict": "stacked",
            "simulator at the end: task completed": "yes",
            "CaP-X: task completed": "yes",
            "CaP-X: the program ran without an error": "yes",
            "last step with a truth line": "end",
        })

    def test_the_trial_in_which_the_green_cube_is_found_at_the_hand(self):
        cells = column(self.report, 2)
        self.assertEqual(cells[""], "trial 2")
        # Up to the lift the two trials are the same.
        for label in ("measured green center, start: sideways / up, mm", "grasp point from red center: sideways / up, mm",
                      "first finger after closing (1 open, 0 shut)", "red cube rise at the lift, mm (program: 200)"):
            self.assertEqual(cells[label], column(self.report, 1)[label], label)
        # The gripper body is then at (0.498, 0.101, 0.110): (-102, +151, +185) mm from the green center.
        self.assertEqual(cells["measured green center, red cube in hand: sideways / up, mm"], "182/+185")
        self.assertEqual(cells["green cube pushed before placing, mm"], "0")
        self.assertEqual(cells["placing height set above green center, mm"], "230")       # 185 + 25 + 20
        # The red cube is let go (-100, +150) mm from the green cube, 240 mm above its center, and falls to the table.
        self.assertEqual(cells["red from green, hand at the place: sideways / up, mm"], "180/+240")
        self.assertEqual(cells["red from green, gripper opened: sideways / up, mm"], "180/-5")
        self.assertEqual(cells["red from green, end: sideways / up, mm"], "180/-5")
        self.assertEqual(cells["position check's verdict"], "not")
        self.assertEqual(cells["simulator at the end: task completed"], "no")
        self.assertEqual(cells["CaP-X: task completed"], "no")

    def test_the_last_line_counts_the_completed_trials(self):
        self.assertEqual(self.report.splitlines()[-1],
                         "CaP-X counted the task completed in 1 of 2 trials; "
                         "the simulator's truth line at the end says completed in 1 of the 2 trials that have one")
        self.assertEqual(len(self.report.splitlines()), 1 + len(truth_report.ROWS) + 1)
        # A log without truth lines (a run of another kind) is not reported as "completed in 0 trials".
        other = truth_report.report(truth_report.read_trials(
            ["STACK CHECK: the red cube center is 0.05 m above the green cube center; horizontal distance 0.011 m; verdict: STACKED",
             "Saved interaction video to outputs/oracle/x/trial_01_sandboxrc_0_reward_1.000_taskcompleted_1/video_combined.mp4 (52 frames)",
             "Trial 1 took 17.18 seconds"]))
        self.assertEqual(other.splitlines()[-1],
                         "CaP-X counted the task completed in 1 of 1 trials; "
                         "the simulator's truth line at the end says completed in 0 of the 0 trials that have one")


class GeometryTest(unittest.TestCase):
    def test_the_direction_a_gripper_points_in_and_its_tilt(self):
        np.testing.assert_allclose(truth_report.own_axis((0.0, 0.0, 1.0, 0.0)), (0.0, 0.0, -1.0), atol=1e-12)
        np.testing.assert_allclose(truth_report.own_axis((1.0, 0.0, 0.0, 0.0)), (0.0, 0.0, 1.0), atol=1e-12)
        # A quarter turn about y turns the z axis into the x axis.
        quarter = (np.sqrt(0.5), 0.0, np.sqrt(0.5), 0.0)
        np.testing.assert_allclose(truth_report.own_axis(quarter), (1.0, 0.0, 0.0), atol=1e-12)
        np.testing.assert_allclose(truth_report.own_axis(TILTED), (0.0, 0.5, -np.sqrt(0.75)), atol=1e-12)
        self.assertAlmostEqual(truth_report.tilt_degrees((0.0, 0.0, 1.0, 0.0)), 0.0)
        self.assertAlmostEqual(truth_report.tilt_degrees(quarter), 90.0)
        self.assertAlmostEqual(truth_report.tilt_degrees((1.0, 0.0, 0.0, 0.0)), 180.0)
        self.assertAlmostEqual(truth_report.tilt_degrees(TILTED), 30.0)
        # The length of the quaternion does not matter, nor its sign.
        self.assertAlmostEqual(truth_report.tilt_degrees((0.0, 0.0, 2.0, 0.0)), 0.0)
        self.assertAlmostEqual(truth_report.tilt_degrees(-TILTED), 30.0)

    def test_the_angle_between_two_directions(self):
        self.assertAlmostEqual(truth_report.angle_degrees((0.0, 0.0, -1.0), (0.0, 0.0, -2.0)), 0.0)
        self.assertAlmostEqual(truth_report.angle_degrees((1.0, 0.0, 0.0), (0.0, 3.0, 0.0)), 90.0)
        self.assertAlmostEqual(truth_report.angle_degrees((0.0, 0.5, -np.sqrt(0.75)), (0.0, 0.0, -1.0)), 30.0)


class CommandTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.folder, True)

    def _run(self, *words):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            status = truth_report.main(["capx_truth_report.py", *words])
        return status, output.getvalue()

    def test_the_command_prints_the_report_of_a_log_file(self):
        path = os.path.join(self.folder, "container.log")
        with open(path, "w", newline="") as file:
            file.write(made_up_log())
        status, printed = self._run(path)
        self.assertEqual(status, 0)
        self.assertEqual(printed, truth_report.report(truth_report.read_trials(io.StringIO(made_up_log(), newline=""))))

    def test_a_log_without_a_trial_and_a_wrong_command_are_reported(self):
        path = os.path.join(self.folder, "empty.log")
        Path(path).write_text("================ readiness check ================\n")
        status, printed = self._run(path)
        self.assertEqual(status, 1)
        self.assertTrue(printed.startswith("no trial found in the log"))
        self.assertEqual(self._run()[0], 2)
        self.assertEqual(self._run(path, path)[0], 2)


if __name__ == "__main__":
    unittest.main()
