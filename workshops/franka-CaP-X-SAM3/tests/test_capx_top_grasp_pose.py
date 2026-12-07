"""Tests of the grasp function that the run kind measure-truth-top-grasp puts
in place of CaP-X's grasp planner (TOP_GRASP_HELPER in
scripts/capx_stack_check_config.py). They prove:
- with the made-up scene of test_capx_base_box_pose.py in place of CaP-X,
  SAM 3 and the simulator: the picture is renewed once, before SAM 3 is
  asked; SAM 3 is asked once; the grasp point is the box center that
  get_object_pose returns for the same scene; neither CaP-X's get_object_pose
  nor its grasp planner is called;
- with the points of a 40 mm cube standing turned about the vertical: the
  grasp point is the cube's center; the gripper points straight down; its
  fingers (they close along the hand's own y axis) close at a right angle to
  two of the cube's faces; the hand is turned by at most 45 degrees; for a
  cube that is not turned the quaternion is CaP-X's "straight down",
  (0, 0, 1, 0);
- it prints its own line and then the grasp in CaP-X's two lines, which
  capx_truth_report.py reads as a grasp without tilt.

Run: python3 -m unittest discover -s workshops/franka-CaP-X-SAM3/tests -v
"""

import contextlib
import io
import math
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import capx_stack_check_config as check  # noqa: E402
import capx_truth_report as truth_report  # noqa: E402
import test_capx_base_box_pose as base_box  # noqa: E402

CUBE_CENTER = np.array([0.55, -0.10, 0.02])
CUBE_SIDE = 0.04


class Renewals:
    """Stands in for robosuite's environment: notes each renewal of the
    picture and how often SAM 3 had been asked by then."""

    def __init__(self, asked):
        self.asked, self.calls = asked, []

    def _update_observables(self, force=False):
        self.calls.append((force, len(self.asked)))


def turned_cube_points(degrees):
    """What a camera above and to one side sees of a 40 mm cube that stands on
    the table turned by the given angle about the vertical: its upper face and
    one side face, in the robot base's frame."""
    half = CUBE_SIDE / 2
    grid = np.linspace(-half, half, 21)
    top = np.array([(u, v, CUBE_SIDE) for u in grid for v in grid])
    side = np.array([(u, -half, z) for u in grid for z in np.linspace(0.0, CUBE_SIDE, 9)])
    points = np.concatenate([top, side])
    angle = math.radians(degrees)
    turn = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    return np.column_stack([points[:, :2] @ turn.T + CUBE_CENTER[:2], points[:, 2]])


def matrix_of(quaternion_wxyz):
    w, x, y, z = quaternion_wxyz
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def grasp_of_points(points):
    """Runs the two helpers as CaP-X runs a program, with the mask and the
    points given instead of taken from a picture; returns the grasp, what was
    printed and the renewals."""
    renewals = Renewals([])
    names = {"get_object_pose": None, "env": types.SimpleNamespace(robosuite_env=renewals)}
    exec(compile(check.BASE_BOX_HELPER + check.TOP_GRASP_HELPER, "program", "exec"), names, names)
    names["base_box_best_mask"] = lambda object_name: ("camera", "rgb", "mask", [0.9])
    names["base_points_of_mask"] = lambda camera, rgb, mask: (points, len(points))
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        grasp = names["top_grasp_pose"]("red cube")
    return grasp, output.getvalue(), renewals


class TopGraspOnTheSceneTest(unittest.TestCase):
    def test_the_picture_is_renewed_before_sam3_is_asked_once_and_the_grasp_point_is_the_box_center(self):
        scene = base_box.ApiScene()
        renewals = Renewals(scene.asked)
        modules, _ = base_box.stand_in_modules()
        # The program has no name sample_grasp_pose: a call of CaP-X's grasp planner would stop it.
        names = {"get_object_pose": scene.get_object_pose, "env": types.SimpleNamespace(robosuite_env=renewals)}
        with mock.patch.dict(sys.modules, modules), contextlib.redirect_stdout(io.StringIO()):
            exec(compile(check.BASE_BOX_HELPER + check.TOP_GRASP_HELPER + 'RESULT = top_grasp_pose("red cube")\n',
                         "program", "exec"), names, names)
        position, quaternion = names["RESULT"]
        self.assertEqual(renewals.calls, [(True, 0)])          # once, forced, before any SAM 3 call
        self.assertEqual(len(scene.asked), 1)
        self.assertEqual(scene.asked[0][0], "red cube")
        self.assertEqual(scene.capx_calls, [])
        # The same center as get_object_pose gives for this scene (test_capx_base_box_pose.py, by hand).
        np.testing.assert_allclose(position, [0.520625, 0.0, 0.05], atol=1e-12)
        (center, _, _), _, _, _ = base_box.ask(base_box.ApiScene(), 'get_object_pose("red cube")')
        np.testing.assert_allclose(position, center, atol=1e-12)
        np.testing.assert_allclose(matrix_of(quaternion)[:, 2], [0.0, 0.0, -1.0], atol=1e-12)


class TopGraspOnATurnedCubeTest(unittest.TestCase):
    def test_the_grasp_is_at_the_center_straight_down_with_the_fingers_square_to_two_faces(self):
        for degrees, hand_turn in ((0, 0), (20, 20), (45, 45), (46, -44), (70, -20), (89, -1)):
            (position, quaternion), _, _ = grasp_of_points(turned_cube_points(degrees))
            np.testing.assert_allclose(position, CUBE_CENTER, atol=1e-9, err_msg=str(degrees))
            hand = matrix_of(quaternion)
            np.testing.assert_allclose(hand[:, 2], [0.0, 0.0, -1.0], atol=1e-12, err_msg=str(degrees))
            # The fingers close along the hand's y axis; the cube's faces look along the turned x and y axes.
            angle = math.radians(degrees)
            face_normals = ((math.cos(angle), math.sin(angle), 0.0), (-math.sin(angle), math.cos(angle), 0.0))
            angles = [truth_report.angle_degrees(hand[:, 1], normal) for normal in face_normals]
            self.assertLess(min(min(a, 180.0 - a) for a in angles), 0.01, degrees)
            # How far the hand is turned from CaP-X's "straight down" (0, 0, 1, 0): at most 45 degrees.
            turned = math.degrees(2.0 * math.atan2(-quaternion[1], quaternion[2]))
            self.assertAlmostEqual(turned, hand_turn, places=9, msg=str(degrees))
            self.assertAlmostEqual(float(np.linalg.norm(quaternion)), 1.0, places=12)

    def test_a_cube_that_is_not_turned_gets_capx_quaternion_for_straight_down(self):
        (_, quaternion), _, _ = grasp_of_points(turned_cube_points(0))
        np.testing.assert_array_equal(quaternion, [0.0, 0.0, 1.0, 0.0])     # control.py:143

    def test_it_prints_its_own_line_and_then_the_grasp_in_capx_lines_which_the_truth_reader_reads(self):
        _, printed, renewals = grasp_of_points(turned_cube_points(20))
        lines = printed.splitlines()
        self.assertEqual(len(lines), 3)
        self.assertEqual(lines[0], f"{check.TOP_GRASP_MARK} red cube | picture renewed | hand turned 20 degrees about "
                                   "the vertical | cube seen from above 40 x 40 mm")
        self.assertEqual(renewals.calls, [(True, 0)])
        self.assertTrue(truth_report.GRASP_POSITION.match(lines[1]))
        self.assertTrue(truth_report.GRASP_QUATERNION.match(lines[2]))
        trial = truth_report.read_trials(lines + ["Trial 1 took 17.10 seconds"])[0]
        np.testing.assert_allclose(trial.grasp_position, CUBE_CENTER, atol=1e-8)
        self.assertAlmostEqual(truth_report.tilt_degrees(trial.grasp_quaternion), 0.0, places=4)


if __name__ == "__main__":
    unittest.main()
