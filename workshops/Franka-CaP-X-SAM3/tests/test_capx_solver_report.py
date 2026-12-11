"""Tests of scripts/capx_solver_report.py and of what scripts/capx_call_report.py
reads and reports about the points goto_pose asks CaP-X's solver for (the
lines "IK ..." and "STAND ..." of scripts/capx_franka_api_with_fixes.py).

Two logs are used:

- tests/data/run-20261206-131507-lines.txt: the lines of the ten-trial run
  of 6 December 2026, 13:15, that these reports read (IK, ARM, TRUTH, the
  grasp's lines, the trial ends), as that run's container.log holds them
  before CaP-X's repeat of the output. CaP-X was as released then and the
  module printed no STAND line yet. The counts asserted are those of that
  run's ik-step-check.txt and of RESULTS.md, "Why the hand misses a point".
  So the tests prove that the reader still reads the lines of the earlier
  module and that the report gives the figures the repair is compared with.
- a made-up trial, printed by the module itself with the stand-ins of
  test_capx_franka_api_with_fixes.py: the made-up arm whose solver moves a
  joint at most 0.05 from the previous answer, and a goto_pose that asks
  again until the answer no longer changes (PatchedCapxApi). In every motion
  the arm's last joint stops 0.004 rad short of where it is sent. The
  program, by hand (the link asked for is 0.107 above the point):
    1 goto_pose to (0.50, 0.10, 0.05) with z_approach 0.1. The point above:
      no previous answer, answered exactly, 2 questions; the arm comes from
      all joints at 0, so one joint travels 0.50. The point: the link goes
      0.10 down in two answers, 3 questions; the hand is 50 mm above the
      point after the first answer.
    2 close_gripper
    3 goto_pose 0.2 higher: four answers, 5 questions; one joint travels 0.20.
    4 goto_pose to (0.80, 0.10, 0.05) with z_approach 0.1. The point above:
      x from 0.50 in six answers, 7 questions; after five questions the
      hand is still 50 mm beside the point; one joint travels 0.30. The
      point: 3 questions.
    5 open_gripper
    6 goto_pose 0.1 higher: 3 questions.
    7 home_pose
  They prove the kinds of move, the figures of the table by kind of move
  (where the motion to a point above stopped comes from the STAND line of
  the point after it), and the solver report's lines for a run in which
  CaP-X asks several times.

Run: python3 -m unittest discover -s workshops/Franka-CaP-X-SAM3/tests -v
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
import capx_solver_report as solver_report  # noqa: E402
import test_capx_franka_api_with_fixes as fixes_test  # noqa: E402
import test_capx_truth_report as truth_world  # noqa: E402

SAVED_LINES = Path(__file__).resolve().parent / "data" / "run-20261206-131507-lines.txt"
GRASP, PLACE = np.array([0.50, 0.10, 0.05]), np.array([0.80, 0.10, 0.05])
UP = np.array([0.0, 0.0, 1.0])


def program(functions):
    functions["goto_pose"](GRASP, truth_world.DOWN, z_approach=0.1)
    functions["close_gripper"]()
    functions["goto_pose"](GRASP + 0.2 * UP, truth_world.DOWN)
    functions["goto_pose"](PLACE, truth_world.DOWN, z_approach=0.1)
    functions["open_gripper"]()
    functions["goto_pose"](PLACE + 0.1 * UP, truth_world.DOWN)
    functions["home_pose"]()


class SavedRunTest(unittest.TestCase):
    """The run of 6 December 2026, 13:15: CaP-X as released, one question per point."""

    @classmethod
    def setUpClass(cls):
        with open(SAVED_LINES) as lines:
            cls.trials = call_report.read_trials(lines)
        cls.report = solver_report.report(cls.trials).splitlines()

    def test_the_reader_reads_the_lines_of_the_earlier_module(self):
        self.assertEqual([trial.number for trial in self.trials], list(range(1, 11)))
        targets = [target for trial in self.trials for call in trial.calls for target in call.targets]
        self.assertEqual(len(targets), 60)
        self.assertEqual({target.questions for target in targets}, {1})
        self.assertTrue(all(target.stand is None and target.settled is None for target in targets))
        self.assertEqual(sum(1 for target in targets if target.previous is None), 1)
        # The first two lines of the file's first goto_pose, as printed.
        first, second = self.trials[0].calls[2].targets
        self.assertEqual((first.point, first.previous, first.step, first.off), ((0.6459, -0.0036, -0.0015), None, None, (0.0, 0.5)))
        self.assertEqual(first.answer, (-0.0051, 0.7996, -0.0006, -1.7821, 0.0007, 2.5817, -2.1703))
        self.assertEqual((first.repeated, first.alone), (None, None))
        self.assertEqual((second.previous, second.step, second.hand), (first.answer, 0.2538, (0.6459, -0.0036, -0.1010)))
        self.assertEqual(second.repeated, {"questions": 5, "settled": True, "off": (0.0, 0.5)})
        self.assertEqual(second.alone, {"off": (0.0, 0.5)})

    def test_every_trial_has_the_six_kinds_of_move_in_the_programs_order(self):
        for trial in self.trials:
            kinds = [motion.kind for motion in call_report.motions(trial) if motion.target is not None]
            self.assertEqual(kinds, list(call_report.SOLVER_KINDS))

    def test_the_solver_report_gives_the_counts_the_repair_is_compared_with(self):
        report = self.report
        self.assertEqual(report[0], "points asked of the solver: 60 in 10 trials | points per trial: [6]")
        self.assertEqual(report[1], "questions CaP-X asked for a point: 1 for 60 | points whose last answer still changed: 0")
        self.assertEqual(report[3], "points CaP-X asked for once, with a previous answer: 59")
        self.assertEqual([line.rsplit(" | ", 1)[1] for line in report[5:9]], ["15", "0", "1", "43"])
        self.assertEqual(report[9], "answers whose largest step is at a limit (within 0.0005 rad): 16 | of them on the point: 16")
        self.assertEqual(report[10], "answers whose every step is below the limits: 27 | of them on the point: 27")
        self.assertEqual(report[11], "answers with a step over a limit: 16 | hand beside the point 0.9 to 57.6 mm "
                                     "| up or down 0.2 to 16.4 mm | over the limit by 0.0087 to 0.3709 rad")
        self.assertEqual(report[12], "the same question repeated (comparison): on the point (below 1 mm) in 59 of 59 "
                                     "| settled within 15 questions in 49")
        self.assertEqual(report[13], "the same question without a previous answer (comparison): on the point (below 1 mm) "
                                     "in 55 of 59")
        self.assertEqual(report[16:22], [
            "  point above the grasp    : 7 of 10 | beside 3.4 to 57.6 mm, up or down -7.0 to +16.4 mm | questions 1",
            "  grasp point              : 1 of 10 | beside 12.7 mm, up or down +5.4 mm | questions 1",
            "  lift after the grasp     : 4 of 10 | beside 1.3 to 10.6 mm, up or down -14.9 to -1.3 mm | questions 1",
            "  point above the place    : 3 of 10 | beside 2.9 to 27.7 mm, up or down -10.0 to -0.5 mm | questions 1",
            "  place point              : 0 of 10 | questions 1",
            "  move up after the release: 0 of 10 | questions 1"])
        self.assertEqual(report[25], "    2 | 0.584 |  1 |   5.0  +1.5")
        self.assertEqual(report[29], "    6 | 0.737 |  1 |  57.6 +16.4")
        self.assertEqual(report[-1], "first points 1 mm or more off: 7 of 10")

    def test_the_table_by_kind_of_move_says_what_this_log_holds_and_what_it_does_not(self):
        rows = {row[0]: row[1:] for row in call_report.arrival_rows(self.trials)}
        # Without STAND lines the log does not hold where the motion to a point above stopped, nor how far a
        # joint travelled.
        self.assertEqual(rows["point above the grasp"], ["10 (0)", "-", "-", "-", "-"])
        self.assertEqual(rows["point above the place"], ["10 (0)", "-", "-", "-", "-"])
        self.assertEqual(rows["grasp point"], ["10 (10)", "0 of 10", "0.0166 to 0.0197", "-", "1 of 10 (13/+8)"])
        self.assertEqual(rows["lift after the grasp"], ["10 (10)", "0 of 10", "0.0165 to 0.0195", "-", "4 of 10 (12/-17)"])
        self.assertEqual(rows["place point"][3:], ["-", "0 of 10"])
        self.assertEqual(rows["home pose"], ["17 (17)", "0 of 17", "0.0163 to 0.0198", "-", "-"])
        self.assertEqual(rows["all with a point"], ["60 (40)", "0 of 40", "0.0163 to 0.0197", "-", "5 of 40 (13/+8)"])


class WithMadeUpTrial(fixes_test.WithModule):
    API = fixes_test.PatchedCapxApi

    def printed(self, lag=-0.004):
        env = fixes_test.IkWorld()
        env.lag = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, lag])
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            program(self.module.FrankaControlApiWithFixes(env).functions())
        return output.getvalue()

    def log(self, lag=-0.004):
        return self.printed(lag) + truth_world.trial_end_lines(1, True)


class MadeUpTrialTest(WithMadeUpTrial):
    def test_the_points_are_read_with_their_questions_and_where_the_arm_stood(self):
        trial, = call_report.read_trials(self.log().splitlines())
        self.assertEqual([len(call.targets) for call in trial.calls], [2, 0, 1, 2, 0, 1, 0])
        targets = [target for call in trial.calls for target in call.targets]
        self.assertEqual([target.questions for target in targets], [2, 3, 5, 7, 3, 3])
        self.assertTrue(all(target.settled for target in targets))
        self.assertTrue(all(target.repeated is None and target.alone is None for target in targets))
        above_grasp, grasp, lift, above_place = targets[:4]
        self.assertEqual((above_grasp.previous, above_grasp.step), (None, None))
        self.assertEqual(above_grasp.first_off, ((0.0, 0.0), (0.0, 0.0)))
        self.assertEqual(grasp.first_off, ((0.0, 50.0), (0.0, 0.0), (0.0, 0.0)))
        self.assertEqual(lift.first_off, ((0.0, -150.0), (0.0, -100.0), (0.0, -50.0), (0.0, 0.0), (0.0, 0.0)))
        # Five of the seven answers are shown; the last answer's figures are the line's own.
        self.assertEqual(above_place.first_off, ((250.0, 50.0), (200.0, 0.0), (150.0, 0.0), (100.0, 0.0), (50.0, 0.0)))
        self.assertEqual((above_place.off, above_place.step), ((0.0, 0.0), 0.3))
        # Where the arm stood: before the first motion at 0; at the question for the grasp point where the
        # motion to the point above stopped, the last joint 0.004 short.
        self.assertEqual(above_grasp.stand, {"joints": (0.0,) * 7, "hand": (0.0, 0.0, -0.107), "together": 0.0})
        self.assertEqual(grasp.stand, {"joints": (0.5, 0.1, 0.257, 0.0, 0.0, 0.0, -0.004), "hand": (0.5, 0.1, 0.15),
                                       "together": 0.004})

    def test_the_kinds_of_move_and_the_table_by_kind(self):
        trials = call_report.read_trials(self.log().splitlines())
        made = call_report.motions(trials[0])
        self.assertEqual([motion.kind for motion in made], list(call_report.SOLVER_KINDS) + ["home pose"])
        np.testing.assert_allclose([motion.travel for motion in made[:6]], [0.5, 0.1, 0.2, 0.3, 0.1, 0.1], atol=1e-9)
        self.assertEqual([motion.joints_off for motion in made], [0.004] * 7)
        self.assertEqual(call_report.arrival_rows(trials), [
            ["point above the grasp", "1 (1)", "0 of 1", "0.0040 to 0.0040", "0.50", "0 of 1"],
            ["grasp point", "1 (1)", "0 of 1", "0.0040 to 0.0040", "0.10", "0 of 1"],
            ["lift after the grasp", "1 (1)", "0 of 1", "0.0040 to 0.0040", "0.20", "0 of 1"],
            ["point above the place", "1 (1)", "0 of 1", "0.0040 to 0.0040", "0.30", "0 of 1"],
            ["place point", "1 (1)", "0 of 1", "0.0040 to 0.0040", "0.10", "0 of 1"],
            ["move up after the release", "1 (1)", "0 of 1", "0.0040 to 0.0040", "0.10", "0 of 1"],
            ["home pose", "1 (1)", "0 of 1", "0.0040 to 0.0040", "-", "-"],
            ["all with a point", "6 (6)", "0 of 6", "0.0040 to 0.0040", "0.50", "0 of 6"]])
        report = call_report.report(trials).splitlines()
        # From the end: the count line, an empty line, the table's eight rows, its heads, its title.
        self.assertEqual(report[-12], "how the arm arrived, by kind of move (1 trials):")
        self.assertEqual([cell.strip() for cell in report[-11].split(" | ")], call_report.ARRIVAL_HEADS)
        self.assertEqual(report[-1], "CaP-X counted the task completed in 1 of 1 trials")

    def test_a_motion_that_stops_at_or_beyond_the_tolerance_is_counted_as_ended_by_the_steps(self):
        rows = call_report.arrival_rows(call_report.read_trials(self.log(lag=-0.03).splitlines()))
        self.assertEqual([row[2] for row in rows], ["1 of 1"] * 7 + ["6 of 6"])
        self.assertEqual(rows[0][3], "0.0300 to 0.0300")

    def test_a_program_with_fewer_moves_and_a_hand_beside_the_point(self):
        # One goto_pose before the gripper closes is the grasp point, one while it is closed the place point.
        trial = call_report.Trial(number=1)
        point = (0.5, 0.1, 0.05)
        target = call_report.Target(point=point, previous=None, answer=(0.0,) * 7, step=None, hand=point, off=(0.0, 0.5))
        truth = {"red": point, "green": point, "gripper": (0.503, 0.104, 0.049), "opening": 1.0, "completed": False}
        for function in ("goto_pose", "close_gripper", "goto_pose", "open_gripper"):
            goto = function == "goto_pose"
            trial.calls.append(call_report.Call(function, point if goto else None, 0.0 if goto else None, (0.0,) * 7, 0.01,
                                                0.02, truth, [target] if goto else []))
        made = call_report.motions(trial)
        self.assertEqual([motion.kind for motion in made], ["grasp point", "place point"])
        # The gripper body is 3 and 4 mm from the point, 5 sideways, and 1 below.
        self.assertEqual(call_report.arrival_rows([trial])[-1], ["all with a point", "2 (2)", "0 of 2", "0.0100 to 0.0100",
                                                                 "-", "2 of 2 (5/-1)"])

    def test_the_solver_report_of_a_run_in_which_capx_asks_several_times(self):
        report = solver_report.report(call_report.read_trials(self.log().splitlines()))
        self.assertEqual(report, "\n".join([
            "points asked of the solver: 6 in 1 trials | points per trial: [6]",
            "questions CaP-X asked for a point: 2 for 1, 3 for 3, 5 for 1, 7 for 1 | points whose last answer still changed: 0",
            "",
            "by kind of move, the answer the arm was sent to 1 mm or more off the point:",
            "  point above the grasp    : 0 of 1 | questions 2 | off after 5 questions: 0 of 1",
            "  grasp point              : 0 of 1 | questions 3 | off after 5 questions: 0 of 1",
            "  lift after the grasp     : 0 of 1 | questions 5 | off after 5 questions: 0 of 1",
            "  point above the place    : 0 of 1 | questions 7 | off after 5 questions: 1 of 1",
            "  place point              : 0 of 1 | questions 3 | off after 5 questions: 0 of 1",
            "  move up after the release: 0 of 1 | questions 3 | off after 5 questions: 0 of 1",
            "",
            "each trial's first point: trial | point asked, x, m | questions | the answer the arm was sent to: "
            "beside, up or down, mm",
            "    1 | 0.500 |  2 |   0.0  -0.5 (no previous answer: first question of the run)",
            "first points 1 mm or more off: 0 of 1"]) + "\n")

    def test_lines_in_another_form_or_order_are_refused(self):
        lines = self.printed().splitlines()
        self.assertEqual([line.split(" ")[0] for line in lines[:6]], ["STAND", "IK", "STAND", "IK", "ARM", "TRUTH"])
        self.assertEqual(len(call_report.read_trials(lines[:6])), 1)
        with self.assertRaises(ValueError):      # an IK line without one of its fields
            call_report.read_trials([lines[1].replace(" | step -", "")])
        with self.assertRaises(ValueError):      # neither settled nor not-settled
            call_report.read_trials([lines[1].replace("2 settled", "2 perhaps")])
        with self.assertRaises(ValueError):      # the second point's line without the first
            call_report.read_trials([lines[3]])
        with self.assertRaises(ValueError):      # a STAND line of another point than the IK line after it
            call_report.read_trials([lines[2], lines[1]])
        with self.assertRaises(ValueError):      # two STAND lines in a row
            call_report.read_trials([lines[0], lines[0]])
        with self.assertRaises(ValueError):      # a STAND line with six joints
            call_report.read_trials([lines[0].replace("| joints 0.0000 ", "| joints ")])
        with self.assertRaises(ValueError):      # solver lines before the ARM line of another function
            call_report.read_trials(lines[:4] + [lines[4].replace("ARM goto_pose | sent 0.5000 0.1000 0.0500 | z_approach 0.1000",
                                                                  "ARM home_pose | sent - | z_approach -")])


class FiguresTest(unittest.TestCase):
    def test_off_is_one_millimeter_or_more_after_the_constant_is_taken_off_the_height(self):
        self.assertEqual(solver_report.beside_up((3.4, 1.8)), (3.4, 1.3))
        self.assertFalse(solver_report.is_off((0.9, 0.3)))      # 0.9 beside, 0.2 below
        self.assertFalse(solver_report.is_off((0.0, 1.4)))      # 0.9 above
        self.assertTrue(solver_report.is_off((1.0, 0.5)))
        self.assertTrue(solver_report.is_off((0.0, 1.5)))
        self.assertTrue(solver_report.is_off((0.0, -0.5)))

    def test_the_step_over_the_limit_is_taken_at_the_joint_where_it_is_largest(self):
        def target(answer):
            return call_report.Target(point=(0.0,) * 3, previous=(0.0,) * 7, answer=answer, step=None, hand=(0.0,) * 3,
                                      off=(0.0, 0.5))
        # Joint 4 may go 0.435 and joint 5 0.522: 0.5 is over for the one and below for the other.
        self.assertAlmostEqual(solver_report.over_limit(target((0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0))), 0.065)
        self.assertAlmostEqual(solver_report.over_limit(target((0.0, 0.0, 0.0, 0.0, -0.5, 0.0, 0.0))), -0.022)
        self.assertAlmostEqual(solver_report.over_limit(target((0.1, 0.0, 0.0, 0.0, 0.0, 0.0, -0.6))), 0.078)


class CommandTest(WithMadeUpTrial):
    def setUp(self):
        super().setUp()
        self.folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.folder, True)

    def _run(self, *words):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            status = solver_report.main(["capx_solver_report.py", *words])
        return status, output.getvalue()

    def test_the_command_prints_the_report_of_a_log_file(self):
        path = os.path.join(self.folder, "container.log")
        Path(path).write_text(self.log())
        self.assertEqual(self._run(path), (0, solver_report.report(call_report.read_trials(self.log().splitlines()))))
        self.assertEqual(self._run(str(SAVED_LINES))[0], 0)

    def test_a_log_without_such_lines_and_a_wrong_command_are_reported(self):
        path = os.path.join(self.folder, "other.log")
        Path(path).write_text("Trial 1 took 17.10 seconds\n")
        self.assertEqual(self._run(path), (1, "no IK line found in the log\n"))
        self.assertEqual(self._run()[0], 2)


if __name__ == "__main__":
    unittest.main()
