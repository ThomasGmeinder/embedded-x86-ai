"""Tests of scripts/capx_call_report.py, the reader of the two lines that
scripts/capx_franka_api_with_fixes.py prints after each of CaP-X's four
motion functions. The lines are made by that module itself, run with the
stand-ins and the made-up world of test_capx_franka_api_with_fixes.py, so the
tests also prove that the reader knows the form the module writes. They
prove:
- the reader finds the trials of a log that also holds other lines, takes
  nothing from CaP-X's repeat of the output at the log's end, and gives one
  row per call, in the program's order, with the figures worked out by hand
  below;
- a motion that ended with the joints at or beyond CaP-X's tolerance is
  marked as stopped by the number of steps, and only for the two functions
  that move the arm;
- a trial whose log ends early is shown as unfinished;
- a truth line that does not follow an ARM line of the same function, and an
  ARM line in another form, are refused.

The made-up world (test_capx_truth_report.py), in the frame of the robot's
base: the red cube's center is at (0.50, 0.10, -0.08), the green cube's at
(0.60, -0.05, -0.075). The program of the test sends the hand to the grasp
point (0.498, 0.101, -0.09), which is (-2, +1, -10) mm from the red center,
closes the gripper, lifts 200 mm, goes to (0.602, -0.049, -0.035), opens the
gripper and goes home. The gripper carries the red cube, whose center stays
(+2, -1, +10) mm from the gripper body; released within 30 mm of the green
center sideways, the cube comes to rest 45 mm above it. In the first trial
the arm's last joint stays 0.03 rad short of where it is sent in every
motion; in the second no joint is off.

Run: python3 -m unittest discover -s workshops/franka-CaP-X-SAM3/tests -v
"""

import contextlib
import io
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import capx_call_report as call_report  # noqa: E402
import test_capx_franka_api_with_fixes as fixes_test  # noqa: E402
import test_capx_truth_report as truth_world  # noqa: E402

GRASP = np.array([0.498, 0.101, -0.09])
PLACE = np.array([0.602, -0.049, -0.035])
GRASP_LINES = ("TOPGRASP red cube | picture renewed | hand turned -28 degrees about the vertical | cube seen from above 40 x 40 mm\n"
               "Grasp sample position for red cube: [ 0.498  0.101 -0.09 ]\n"
               "Grasp sample quaternion wxyz for red cube: [0. 0. 1. 0.]\n")


def program(functions, upto=None):
    """The calls of the test's program; with upto, only that many."""
    calls = [lambda: functions["goto_pose"](GRASP, truth_world.DOWN, z_approach=0.1),
             lambda: functions["close_gripper"](),
             lambda: functions["goto_pose"](GRASP + np.array([0.0, 0.0, 0.2]), truth_world.DOWN),
             lambda: functions["goto_pose"](PLACE, truth_world.DOWN, z_approach=0.1),
             lambda: functions["open_gripper"](),
             lambda: functions["home_pose"]()]
    for call in calls[:upto]:
        call()


class WithLog(fixes_test.WithModule):
    def printed(self, lag, upto=None):
        env = fixes_test.ArmWorld()
        env.lag = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, lag])
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            program(self.module.FrankaControlApiWithFixes(env).functions(), upto)
        return GRASP_LINES + output.getvalue()

    def log(self):
        """Two trials as a run's container.log holds them, and after them
        CaP-X's repeat of the first trial's output."""
        server_line = 'INFO:     127.0.0.1:47784 - "POST /segment HTTP/1.1" 200 OK\n'
        first, second = self.printed(-0.03), self.printed(0.0)
        live = ""
        for number, text, completed in ((1, first, True), (2, second, True)):
            live += "".join(server_line + line + "\n" for line in text.splitlines())
            live += truth_world.trial_end_lines(number, completed)
        repeat = "-" * 100 + "\nGenerated program:\n# Code block 0\n\nEnvironment response:\n  Stdout: " + first
        return (live + repeat).replace("\n", "\r\n")


def table(report: str, trial: int) -> list[list[str]]:
    """The rows of one trial's table in a report, as cells."""
    blocks = report.split("\n\n")
    return [[cell.strip() for cell in line.split(" | ")] for line in blocks[trial - 1].splitlines()[1:]]


class ReadTest(WithLog):
    def test_two_trials_are_read_with_one_row_per_call_and_the_repeat_is_left_out(self):
        log = self.log()
        self.assertEqual(log.count("ARM home_pose "), 3)       # two live, one in CaP-X's repeat
        trials = call_report.read_trials(io.StringIO(log, newline=""))
        self.assertEqual([trial.number for trial in trials], [1, 2])
        for trial in trials:
            self.assertEqual([call.function for call in trial.calls],
                             ["goto_pose", "close_gripper", "goto_pose", "goto_pose", "open_gripper", "home_pose"])
            self.assertEqual(trial.grasp_position, (0.498, 0.101, -0.09))
            self.assertEqual((trial.hand_turned, trial.capx_completed), (-28, True))
            self.assertEqual([call.sent is None for call in trial.calls], [False, True, False, False, True, True])
            self.assertEqual([call.z_approach for call in trial.calls], [0.1, None, 0.0, 0.1, None, None])
            self.assertTrue(all(call.truth is not None and call.tolerance == 0.02 for call in trial.calls))
        self.assertEqual(trials[0].calls[0].joints_off, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.03))
        self.assertEqual(trials[1].calls[0].together, 0.0)

    def test_the_rows_of_the_trial_in_which_the_last_joint_stays_short(self):
        report = call_report.report(call_report.read_trials(io.StringIO(self.log(), newline="")))
        self.assertEqual(report.splitlines()[0],
                         "trial 1 | CaP-X: task completed yes | grasp point 0.498 0.101 -0.090 | hand turned -28 degrees "
                         "| CaP-X stops moving below 0.02 rad")
        rows = table(report, 1)
        self.assertEqual(rows[0], call_report.HEADS)
        short = "0.030 (stopped by steps)"
        # sent from red: hypot(2, 1) = 2.2 sideways, 10 below. red from green: hypot(100, 150) = 180.3, 5 below.
        self.assertEqual(rows[1], ["1 goto_pose", short, "joint 7: -0.030", "0/+0", "2/-10", "2/-10", "180/-5", "+0",
                                   "1.00", "no"])
        # The gripper functions move no joint: the same distance is not marked.
        self.assertEqual(rows[2], ["2 close_gripper", "0.030", "joint 7: -0.030", "-", "-", "2/-10", "180/-5", "+0",
                                   "0.50", "no"])
        # Lifted: the point sent is 200 mm above the grasp point, the cube came along.
        self.assertEqual(rows[3], ["3 goto_pose", short, "joint 7: -0.030", "0/+0", "2/-10", "2/-10", "180/+195", "+200",
                                   "0.50", "no"])
        # At the place the gripper is (+2, +1, +40) mm from the green center, the cube (+2, -1, +10) from the gripper.
        self.assertEqual(rows[4], ["4 goto_pose", short, "joint 7: -0.030", "0/+0", "2/-10", "2/-10", "4/+50", "+55",
                                   "0.50", "no"])
        # Released, the cube rests 45 mm above the green center: the gripper body is then 5 mm below the cube's
        # center, and the cube 50 mm above its start.
        self.assertEqual(rows[5], ["5 open_gripper", "0.030", "joint 7: -0.030", "-", "-", "2/-5", "4/+45", "+50",
                                   "1.00", "yes"])
        # Home is at (0.3, 0, 0.4): (-304, +50, +430) mm from the cube.
        self.assertEqual(rows[6], ["6 home_pose", short, "joint 7: -0.030", "-", "-", "308/+430", "4/+45", "+50",
                                   "1.00", "yes"])
        self.assertEqual(len(rows), 7)

    def test_the_trial_without_a_joint_off_is_not_marked_and_the_last_line_counts(self):
        report = call_report.report(call_report.read_trials(io.StringIO(self.log(), newline="")))
        rows = table(report, 2)
        self.assertEqual([row[1] for row in rows[1:]], ["0.000"] * 6)
        self.assertEqual([row[3:] for row in rows[1:]], [row[3:] for row in table(report, 1)[1:]])
        self.assertEqual(report.splitlines()[-1], "CaP-X counted the task completed in 2 of 2 trials")

    def test_a_log_that_ends_in_the_middle_of_a_trial_gives_an_unfinished_trial(self):
        trials = call_report.read_trials(self.printed(0.0, upto=2).splitlines())
        self.assertEqual(len(trials), 1)
        self.assertIsNone(trials[0].number)
        report = call_report.report(trials)
        self.assertTrue(report.startswith("trial unfinished | CaP-X: task completed - | grasp point 0.498 0.101 -0.090"))
        self.assertEqual([row[0] for row in table(report, 1)[1:]], ["1 goto_pose", "2 close_gripper"])
        # The log may also end between a call's two lines.
        lines = self.printed(0.0, upto=2).splitlines()[:-1]
        self.assertTrue(lines[-1].startswith("ARM close_gripper"))
        rows = table(call_report.report(call_report.read_trials(lines)), 1)
        self.assertEqual(rows[2], ["2 close_gripper", "0.000", "joint 1: +0.000", "-", "-", "-", "-", "-", "-", "-"])

    def test_lines_in_another_form_or_order_are_refused(self):
        lines = self.printed(0.0, upto=1).splitlines()
        arm, truth = lines[-2], lines[-1]
        self.assertEqual(len(call_report.read_trials([arm, truth])), 1)
        with self.assertRaises(ValueError):      # a truth line without the ARM line before it
            call_report.read_trials([truth])
        with self.assertRaises(ValueError):      # two truth lines after one ARM line
            call_report.read_trials([arm, truth, truth])
        with self.assertRaises(ValueError):      # a truth line of another function
            call_report.read_trials([arm, truth.replace("TRUTH goto_pose", "TRUTH home_pose")])
        with self.assertRaises(ValueError):      # six joints
            call_report.read_trials([arm.replace("joints off target 0.0000 ", "joints off target ")])
        with self.assertRaises(ValueError):      # an ARM line of another form
            call_report.read_trials(["ARM goto_pose | sent 0.5 0.1 -0.09 | joints 0.0"])


class CommandTest(WithLog):
    def setUp(self):
        super().setUp()
        self.folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.folder, True)

    def _run(self, *words):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            status = call_report.main(["capx_call_report.py", *words])
        return status, output.getvalue()

    def test_the_command_prints_the_report_of_a_log_file(self):
        path = os.path.join(self.folder, "container.log")
        with open(path, "w", newline="") as file:
            file.write(self.log())
        status, printed = self._run(path)
        self.assertEqual(status, 0)
        self.assertEqual(printed, call_report.report(call_report.read_trials(io.StringIO(self.log(), newline=""))))

    def test_a_log_without_such_lines_and_a_wrong_command_are_reported(self):
        path = os.path.join(self.folder, "other.log")
        Path(path).write_text("Trial 1 took 17.10 seconds\n")
        status, printed = self._run(path)
        self.assertEqual((status, printed), (0, call_report.report(call_report.read_trials(["Trial 1 took 17.10 seconds"]))))
        Path(path).write_text("================ readiness check ================\n")
        status, printed = self._run(path)
        self.assertEqual((status, printed), (1, "no trial with ARM lines found in the log\n"))
        self.assertEqual(self._run()[0], 2)


if __name__ == "__main__":
    unittest.main()
