"""Tests of the cube position function that the run kind measure-truth-base-box
puts in place of CaP-X's get_object_pose (BASE_BOX_HELPER in
scripts/capx_stack_check_config.py), with the made-up scene of
test_capx_sam3_probe_report.py in place of CaP-X, SAM 3 and the simulator,
and with stand-ins for open3d and for CaP-X's two helper modules, which this
computer does not have. They prove:
- after the helper's lines the name get_object_pose is this workshop's
  function and CaP-X's own function is kept under another name and is not
  called;
- the function asks SAM 3 once, with the picture of the observation and the
  object's name, and takes the mask with the highest score;
- it returns the center and the sides of the box along the robot base's axes
  around the mask's points, worked out by hand below, also when the camera is
  turned a quarter against the base, and the quaternion of "not turned";
- the points that open3d's dropping removes are not in the box, and the
  dropping is called with CaP-X's two numbers;
- CaP-X's indexing of the points is kept when a pixel has no depth;
- it prints its own line and then CaP-X's lines, which capx_truth_report.py
  reads; without return_bbox_extent it prints no extent line and returns None
  for the sides;
- when SAM 3 returns nothing the program stops.

By hand, for the red cube of the made-up scene (see the text at the top of
test_capx_sam3_probe_report.py; the cube's center is (0.5, 0, 0.05), the
table is at z = 0, the camera looks straight down):
- the mask's 90 points span x 0.46625..0.575, y -0.05..0.05, z 0..0.1 in the
  robot-base frame: center (0.520625, 0, 0.05), sides 0.10875 x 0.1 x 0.1;
- without the 18 table points (the stand-in for the dropping removes the
  points at the table's depth 1.0): x 0.46625..0.545, y -0.045..0.045, z 0.1:
  center (0.505625, 0, 0.1), sides 0.07875 x 0.09 x 0;
- with the camera turned a quarter about the vertical (its pose quaternion is
  then (0, 0.707, 0.707, 0)) the same depth picture shows the scene turned: a
  camera point (x, y, z) lies at (0.5 + y, x, 1 - z), so the mask's points
  span x 0.45..0.55, y -0.03375..0.075, z 0..0.1: center (0.5, 0.020625,
  0.05), sides 0.1 x 0.10875 x 0.1.

Run: python3 -m unittest discover -s workshops/Franka-CaP-X-SAM3/tests -v
"""

import contextlib
import io
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import capx_sam3_probe_report as report  # noqa: E402
import capx_stack_check_config as check  # noqa: E402
import capx_truth_report as truth_report  # noqa: E402
import test_capx_sam3_probe_report as probe  # noqa: E402

CAMERA_QUARTER = np.array([0.0, np.sqrt(0.5), np.sqrt(0.5), 0.0])
TABLE_DEPTH = 1.0


class ApiScene(probe.Scene):
    """The made-up scene as CaP-X's API object: get_object_pose is its bound
    function, its env is itself, and it has the SAM 3 client."""

    def __init__(self, camera_quat=probe.CAMERA_DOWN):
        super().__init__()
        self._env = self
        self.observation["robot0_robotview"]["pose"] = np.concatenate([probe.CAMERA_AT, camera_quat])
        self.capx_calls = []

    def get_object_pose(self, name, return_bbox_extent=False):
        self.capx_calls.append(name)
        return super().get_object_pose(name, return_bbox_extent)


def stand_in_modules(dropped_depth=None):
    """Stand-ins for open3d and for capx.utils.camera_utils and
    capx.utils.depth_utils, and the list of the dropping's calls. The
    dropping removes the points at the depth dropped_depth, or none."""
    dropping_calls = []

    def obs_get_rgb(obs):
        return {key: value["images"]["rgb"] for key, value in obs.items()
                if isinstance(value, dict) and "rgb" in value.get("images", {})}

    def depth_color_to_pointcloud(depth, img, intrinsics):
        # CaP-X's function (capx/utils/depth_utils.py:80-105): the points with a usable depth, row by row.
        points = report.picture_points(depth, intrinsics)
        z = points[:, 2]
        usable = ~np.isnan(points).any(axis=1) & ~np.isinf(points).any(axis=1) & (z <= 20.0) & (z >= 0.015)
        return points[usable], img.reshape(-1, 3)[usable] / 255.0

    class PointCloud:
        points = None

        def remove_statistical_outlier(self, nb_neighbors, std_ratio):
            dropping_calls.append((nb_neighbors, std_ratio))
            points = np.asarray(self.points)
            keep = np.ones(len(points), dtype=bool)
            if dropped_depth is not None:
                keep = ~np.isclose(points[:, 2], dropped_depth)
            left = PointCloud()
            left.points = points[keep]
            return left, list(np.where(keep)[0])

    open3d = types.ModuleType("open3d")
    open3d.geometry = types.SimpleNamespace(PointCloud=PointCloud)
    open3d.utility = types.SimpleNamespace(Vector3dVector=np.asarray)
    capx, utils = types.ModuleType("capx"), types.ModuleType("capx.utils")
    camera_utils, depth_utils = types.ModuleType("capx.utils.camera_utils"), types.ModuleType("capx.utils.depth_utils")
    camera_utils.obs_get_rgb, depth_utils.depth_color_to_pointcloud = obs_get_rgb, depth_color_to_pointcloud
    capx.utils, utils.camera_utils, utils.depth_utils = utils, camera_utils, depth_utils
    modules = {"open3d": open3d, "capx": capx, "capx.utils": utils, "capx.utils.camera_utils": camera_utils,
               "capx.utils.depth_utils": depth_utils}
    return modules, dropping_calls


def ask(scene, call='get_object_pose("red cube", return_bbox_extent=True)', dropped_depth=None):
    """Runs the helper and one call as CaP-X runs a program; returns the
    call's result, what was printed, the dropping's calls and the names."""
    modules, dropping_calls = stand_in_modules(dropped_depth)
    names = {"get_object_pose": scene.get_object_pose}
    output = io.StringIO()
    with mock.patch.dict(sys.modules, modules), contextlib.redirect_stdout(output):
        exec(compile(check.BASE_BOX_HELPER + "RESULT = " + call + "\n", "program", "exec"), names, names)
    return names["RESULT"], output.getvalue(), dropping_calls, names


class BaseBoxPoseTest(unittest.TestCase):
    def test_the_name_get_object_pose_is_the_new_function_and_capx_function_is_kept_and_not_called(self):
        scene = ApiScene()
        _, _, _, names = ask(scene)
        self.assertIs(names["get_object_pose"], names["base_box_object_pose"])
        self.assertEqual(names["capx_get_object_pose"], scene.get_object_pose)
        self.assertEqual(scene.capx_calls, [])

    def test_sam3_is_asked_once_with_the_observations_picture_and_the_best_mask_is_taken(self):
        scene = ApiScene()
        (center, _, sides), _, _, _ = ask(scene)
        self.assertEqual(len(scene.asked), 1)
        self.assertEqual(scene.asked[0][0], "red cube")
        self.assertIs(scene.asked[0][1], scene.rgb)
        # The best mask is the second of three; the first is empty and the third holds the whole picture.
        np.testing.assert_allclose(center, [0.520625, 0.0, 0.05], atol=1e-12)
        np.testing.assert_allclose(sides, [0.10875, 0.1, 0.1], atol=1e-12)

    def test_the_box_runs_along_the_robot_bases_axes_and_the_quaternion_says_not_turned(self):
        (center, quaternion, sides), _, _, _ = ask(ApiScene())
        np.testing.assert_allclose(center, [0.520625, 0.0, 0.05], atol=1e-12)
        np.testing.assert_allclose(sides, [0.10875, 0.1, 0.1], atol=1e-12)     # the third side is the vertical one
        np.testing.assert_array_equal(quaternion, [1.0, 0.0, 0.0, 0.0])
        # With the camera turned a quarter the points are turned with it, not the box's axes.
        (center, _, sides), _, _, _ = ask(ApiScene(CAMERA_QUARTER))
        np.testing.assert_allclose(center, [0.5, 0.020625, 0.05], atol=1e-12)
        np.testing.assert_allclose(sides, [0.1, 0.10875, 0.1], atol=1e-12)

    def test_the_points_the_dropping_removes_are_not_in_the_box_and_capx_numbers_are_used(self):
        (center, _, sides), printed, dropping_calls, _ = ask(ApiScene(), dropped_depth=TABLE_DEPTH)
        np.testing.assert_allclose(center, [0.505625, 0.0, 0.1], atol=1e-12)
        np.testing.assert_allclose(sides, [0.07875, 0.09, 0.0], atol=1e-12)
        self.assertEqual(dropping_calls, [(20, 2.0)])     # capx/integrations/franka/control.py:246
        self.assertEqual(printed.splitlines()[0], "BASEBOX red cube | best score 0.9 of 3 masks | 72 of 90 points kept")

    def test_a_faultless_mask_gives_the_box_around_the_cubes_points_as_the_report_computes_them(self):
        scene = ApiScene()
        (center, _, sides), _, _, _ = ask(scene, 'get_object_pose("green cube", return_bbox_extent=True)')
        view = scene.observation["robot0_robotview"]
        points = report.picture_points(view["images"]["depth"][:, :, 0], view["intrinsics"])
        in_base = report.to_base(report.chosen_points(points, scene.green_seen), view["pose"])
        np.testing.assert_allclose(center, (in_base.min(axis=0) + in_base.max(axis=0)) / 2, atol=1e-12)
        np.testing.assert_allclose(sides, in_base.max(axis=0) - in_base.min(axis=0), atol=1e-12)
        # The camera sees the cube's upper face and the two sides that face it: the box's upper side is the cube's
        # (z = 0.1), and its center is within a pixel's width (11 mm on the table) of the cube's, sideways.
        self.assertAlmostEqual(center[2] + sides[2] / 2, 0.1)
        self.assertLess(np.abs(center[:2] - probe.GREEN_AT[:2]).max(), 0.011)

    def test_capx_indexing_is_kept_when_a_pixel_has_no_depth(self):
        scene = ApiScene()
        scene.observation["robot0_robotview"]["images"]["depth"][0, 0, 0] = np.nan
        (center, _, sides), _, _, _ = ask(scene)
        np.testing.assert_allclose(center, [0.520625, 0.0, 0.05], atol=1e-12)
        np.testing.assert_allclose(sides, [0.10875, 0.1, 0.1], atol=1e-12)

    def test_it_prints_its_own_line_and_then_capx_lines_which_the_truth_reader_reads(self):
        _, printed, _, _ = ask(ApiScene())
        lines = printed.splitlines()
        self.assertEqual(len(lines), 4)
        self.assertEqual(lines[0], f"{check.BASE_BOX_MARK} red cube | best score 0.9 of 3 masks | 90 of 90 points kept")
        position = truth_report.OBJECT_POSITION.match(lines[1])
        self.assertEqual(position.group(1), "red cube")
        np.testing.assert_allclose(truth_report.numbers(position.group(2), 3), [0.520625, 0.0, 0.05], atol=1e-8)
        self.assertEqual(lines[2], "Object quaternion wxyz for red cube: [1. 0. 0. 0.]")
        trials = truth_report.read_trials(lines + ["Trial 1 took 17.10 seconds"])
        np.testing.assert_allclose(trials[0].extent["red cube"], [0.10875, 0.1, 0.1], atol=1e-8)

    def test_without_the_extent_it_prints_no_extent_line_and_returns_none_for_the_sides(self):
        (center, quaternion, sides), printed, _, _ = ask(ApiScene(), 'get_object_pose("red cube")')
        np.testing.assert_allclose(center, [0.520625, 0.0, 0.05], atol=1e-12)
        self.assertIsNone(sides)
        self.assertEqual(len(printed.splitlines()), 3)
        self.assertNotIn("Object extent", printed)

    def test_without_a_sam3_answer_the_program_stops(self):
        scene = ApiScene()
        scene.sam3_seg_fn = lambda image, text_prompt: []
        with self.assertRaises(ValueError):
            ask(scene)


if __name__ == "__main__":
    unittest.main()
