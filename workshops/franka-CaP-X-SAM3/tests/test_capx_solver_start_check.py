"""Tests of the parts of scripts/capx_solver_start_check.py that need no
solver: the targets it asks, the reading of CaP-X's home posture from source
text, and the counting. The questions themselves are asked inside the Ryzers
image, where CaP-X and its solver library are. They prove:
- the hand's orientation for a turn is the one in the trial's log, and the
  link is asked for 0.107 m above the point;
- the grid has every combination once, and --stride takes every N-th;
- the home posture is read from the np.array literal of home_pose, a
  commented-out line is not read, and a wrong number of values is refused;
- a joint on a bound or past it is named, one inside is not;
- an answer misses its target by place (1 mm or more) or by orientation
  (1 degree or more); a target is reachable when one way did not miss it;
- the summary counts the misses among the reachable targets apart.

Run: python3 -m unittest discover -s workshops/franka-CaP-X-SAM3/tests -v
"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import capx_solver_start_check as check  # noqa: E402

# CaP-X's home_pose as released (capx/integrations/franka/control.py:503-526).
HOME_POSE_SOURCE = '''    def home_pose(self) -> None:
        """
        Move the robot to a safe home pose.
        """
        self._log_step("home_pose", "Moving robot to home configuration …")

        # joints = np.array([0.0, -0.5, 0.0, -2.0, 0.0, 1.5, 0.8])
        joints = np.array(
            [
                -2.95353726e-02,
                1.69197371e-01,
                2.39244731e-03,
                -2.64089311e00,
                -2.01237851e-03,
                2.94565778e00,
                8.31390616e-01,
            ]
        )
        self._env.move_to_joints_blocking(joints)
'''
LOWER = np.array([-2.7473, -1.6128, -2.7473, -2.9218, -2.7473, 0.1325, -2.7473, 0.0])
UPPER = np.array([2.7473, 1.6128, 2.7473, -0.2198, 2.7473, 3.6025, 2.7473, 0.04])


class TargetsTest(unittest.TestCase):
    def test_the_orientation_is_the_one_of_the_trials_log(self):
        np.testing.assert_allclose(check.down_quaternion(-36.0), [0.0, 0.30901699, 0.95105652, 0.0], atol=1e-8)
        np.testing.assert_allclose(check.down_quaternion(-11.0), [0.0, 0.09584575, 0.9953962, 0.0], atol=1e-8)
        np.testing.assert_allclose(check.down_quaternion(0.0), [0.0, 0.0, 1.0, 0.0], atol=1e-12)

    def test_the_link_is_asked_for_above_the_point(self):
        np.testing.assert_allclose(check.target((0.5, 0.1, -0.1), 0.0), [0, 0, 1, 0, 0.5, 0.1, 0.007], atol=1e-12)
        six = check.trial_targets()
        self.assertEqual(len(six), 6)
        np.testing.assert_allclose(six[0], [0.0, 0.30901699, 0.95105652, 0.0, 0.4597, 0.0455, 0.1057], atol=1e-8)

    def test_the_grid_holds_every_combination_once(self):
        grid = check.grid_targets()
        self.assertEqual(len(grid), 7 * 5 * 2 * 13)
        self.assertEqual(len({tuple(np.round(one, 6)) for one in grid}), len(grid))
        positions = np.array([one[4:] for one in grid])
        np.testing.assert_allclose(positions.min(axis=0), [0.40, -0.20, 0.007], atol=1e-9)
        np.testing.assert_allclose(positions.max(axis=0), [0.70, 0.20, 0.107], atol=1e-9)
        self.assertEqual(len(check.grid_targets(45)), 21)
        np.testing.assert_array_equal(check.grid_targets(45)[1], grid[45])
        cells = check.grid_cells()
        self.assertEqual(cells[0], (0.40, -0.20, -0.10, -90))
        self.assertEqual(cells[13], (0.40, -0.20, 0.00, -90))
        np.testing.assert_array_equal(grid[14], check.target((0.40, -0.20, 0.00), -75))
        narrow = check.grid_cells(widest_turn=45)
        self.assertEqual(len(narrow), 7 * 5 * 2 * 7)
        self.assertEqual({cell[3] for cell in narrow}, {-45, -30, -15, 0, 15, 30, 45})
        self.assertEqual(len(check.grid_targets(widest_turn=45)), len(narrow))

    def test_a_chain_walks_every_target_once_and_never_turns_the_hand_end_to_end(self):
        cells = check.grid_cells()
        order = check.chain_order(cells)
        self.assertEqual(sorted(order), list(range(len(cells))))
        self.assertEqual(order[:14], list(range(13)) + [25])
        turns = [cells[index][3] for index in order]
        self.assertEqual(max(abs(after - before) for before, after in zip(turns, turns[1:])), 15)

    def test_the_misses_are_counted_for_each_label(self):
        on = {"sideways": 0.0, "up": 0.0, "turned": 0.0}
        off = {"sideways": 5.0, "up": 0.0, "turned": 0.0}
        self.assertEqual(check.misses_by([off, on, off, off], [-90, -90, 15, -90]), "-90: 2, 15: 1")
        self.assertEqual(check.misses_by([on, on], [0, 15]), "none")


class HomePostureTest(unittest.TestCase):
    def test_the_posture_is_read_from_the_literal_and_not_from_the_commented_line(self):
        np.testing.assert_allclose(
            check.home_joints(HOME_POSE_SOURCE),
            [-0.0295353726, 0.169197371, 0.00239244731, -2.64089311, -0.00201237851, 2.94565778, 0.831390616])

    def test_another_form_of_the_source_is_refused(self):
        with self.assertRaisesRegex(ValueError, "no np.array literal"):
            check.home_joints("def home_pose(self):\n    self._env.go_home()\n")
        with self.assertRaisesRegex(ValueError, "holds 6 joint values"):
            check.home_joints("joints = np.array([0.0, -0.5, 0.0, -2.0, 0.0, 1.5])")

    def test_the_reset_posture_is_home_with_joint_7_half_a_turn_back(self):
        home = np.append(check.home_joints(HOME_POSE_SOURCE), 0.02)
        reset = check.reset_joints(home)
        np.testing.assert_allclose(reset[:6], home[:6])
        self.assertAlmostEqual(reset[6], 0.831390616 - np.pi)
        self.assertAlmostEqual(reset[7], 0.02)
        self.assertAlmostEqual(home[6], 0.831390616)  # the posture given is not changed

    def test_every_way_of_asking_has_its_own_name_and_known_parts(self):
        self.assertEqual(len({way[0] for way in check.WAYS}), len(check.WAYS))
        for name, model, previous, again, search in check.WAYS:
            self.assertIn(model, ("released", "start home", "start reset"), name)
            self.assertIn(previous, ("none", "home", "reset"), name)
            self.assertIn(search, ("server", "previous", "rest"), name)
            self.assertIsInstance(again, bool, name)
            # A search started at the previous answer needs one for the first question too.
            self.assertFalse(search != "server" and previous == "none", name)


class CountingTest(unittest.TestCase):
    def test_a_joint_on_a_bound_or_past_it_is_named(self):
        # The first answer of the trial of 6 December 2026: joints 5 and 6 on their bounds.
        answer = [0.2610, 0.7587, -0.2498, -1.8966, -2.7473, 3.6031, 1.1472, 0.02]
        self.assertEqual(check.on_bound(answer, LOWER, UPPER), [5, 6])
        # An answer of the morning's run, all joints inside.
        inside = [-0.0051, 0.7996, -0.0006, -1.7821, 0.0007, 2.5817, -2.1703, 0.02]
        self.assertEqual(check.on_bound(inside, LOWER, UPPER), [])

    def test_the_miss_is_sideways_and_in_height(self):
        sideways, up = check.miss_mm([0.503, 0.104, 0.095], [0.5, 0.1, 0.1])
        self.assertAlmostEqual(sideways, 5.0)
        self.assertAlmostEqual(up, -5.0)
        self.assertTrue(check.is_off(1.0, 0.0))
        self.assertTrue(check.is_off(0.0, -1.0))
        self.assertFalse(check.is_off(0.9, 0.9))

    def test_the_turn_between_two_orientations_is_an_angle(self):
        self.assertAlmostEqual(check.turned_degrees(check.down_quaternion(-36.0), check.down_quaternion(-36.0)), 0.0)
        self.assertAlmostEqual(check.turned_degrees(check.down_quaternion(-36.0), check.down_quaternion(-30.0)), 6.0)
        # q and -q are the same orientation.
        self.assertAlmostEqual(check.turned_degrees(-check.down_quaternion(10.0), check.down_quaternion(10.0)), 0.0)
        self.assertAlmostEqual(check.turned_degrees([1, 0, 0, 0], [0, 0, 1, 0]), 180.0)

    def test_an_answer_misses_by_place_or_by_orientation(self):
        self.assertFalse(check.missed({"sideways": 0.9, "up": -0.9, "turned": 0.9}))
        self.assertTrue(check.missed({"sideways": 1.0, "up": 0.0, "turned": 0.0}))
        self.assertTrue(check.missed({"sideways": 0.0, "up": 0.0, "turned": 1.0}))

    def test_a_target_is_reachable_when_one_way_did_not_miss_it(self):
        on = {"sideways": 0.0, "up": 0.0, "turned": 0.0}
        off = {"sideways": 5.0, "up": 0.0, "turned": 0.0}
        self.assertEqual(check.reachable({"one": [on, off, off], "other": [on, on, off]}), [True, True, False])

    def test_the_summary_counts_the_misses_among_the_reachable_targets_apart(self):
        rows = [
            {"sideways": 0.0, "up": 0.0, "turned": 0.0, "bound": [], "questions": 1},
            {"sideways": 6.5, "up": -11.0, "turned": 2.5, "bound": [5, 6], "questions": 1},
            {"sideways": 0.2, "up": 1.4, "turned": 0.1, "bound": [], "questions": 1},
            {"sideways": 30.0, "up": 0.0, "turned": 0.0, "bound": [7], "questions": 1},
        ]
        self.assertEqual(
            check.summary(rows, [True, True, True, False]),
            "missed 3 of 4 targets | missed 2 of the 3 reachable targets | joints on a bound in these: 5-6: 1, "
            "none: 1 | largest: sideways 6.5 mm, up or down 11.0 mm, turned 2.5 degrees | "
            "questions per target: 1 to 1")
        self.assertEqual(
            check.summary([{"sideways": 0.0, "up": 0.5, "turned": 0.0, "bound": [], "questions": 4},
                           {"sideways": 0.3, "up": 0.0, "turned": 0.0, "bound": [], "questions": 9}], [True, True]),
            "missed 0 of 2 targets | missed 0 of the 2 reachable targets | questions per target: 4 to 9")


if __name__ == "__main__":
    unittest.main()
