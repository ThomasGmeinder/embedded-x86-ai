"""Tests of scripts/capx_sam3_probe_report.py and of the record helper that
the run kind measure-sam3 executes (scripts/capx_stack_check_config.py), with
a small made-up scene in place of CaP-X, SAM 3 and the simulator. They prove:
- the helper asks SAM 3 three times per cube with the picture of the
  observation, keeps each time the mask with the highest score (CaP-X's
  choice), records CaP-X's own answer and the simulator's cubes, and writes
  one file into the folder the environment variable names; without that
  variable, or when SAM 3 returns nothing, the program stops;
- the report turns the simulator's cubes into the robot-base frame (the
  made-up base stands elsewhere and is turned a quarter), says what each mask
  point lies on, and gives the centers and sides worked out by hand below for
  the box around the mask's points, around only its points on the cube, and
  around all of the cube's points;
- a picture that is older than the simulator's state is recognised and
  measured against the stored cube places;
- CaP-X's indexing of the points is repeated as CaP-X does it, also when a
  pixel has no depth;
- the picture it writes marks the mask's points beside the cube and the
  cube's points the mask misses;
- a folder without records is refused.

The made-up scene, in the robot-base frame (z up, the table at z = 0): a
camera 1 m above the table at (0.5, 0, 1.0) looks straight down; its picture
is 80 x 80 pixels with the focal length 80 pixels. Both cubes have the side
100 mm and stand on the table, the red one at (0.5, 0), the green one at
(0.705, 0.105). The depth picture is made by cutting each pixel's ray with
the cubes and the table. The red cube is straight below the camera, which
sees only its upper face, at the depth 0.9 m: the 9 x 9 pixels 36..44. Of the
green cube the camera sees the upper face (columns 54..62, rows 27..35) and
a strip of the side that faces it; the green "SAM 3" mask is exactly what the
rays hit of it, so the tests of the green cube state what must hold for a
mask without any fault rather than numbers worked out by hand.

The red "SAM 3" mask misses the face's column 36 and holds two columns of
table beside the face (columns 45 and 46). The stand-in for open3d's box is
the box along the camera's axes around all points. By hand, for the red cube:
- the mask holds 72 points on the upper face and 18 on the table; the
  farthest table point is at x = 0.075, y = 0.05, so 90.1 mm from the center;
- its points span x -0.03375..0.075, y -0.05..0.05 and the depths 0.9..1.0:
  the box's center is (+20.6, 0, 0) mm from the cube's center, its sides are
  108.75 x 100 x 100 mm;
- only the 72 points on the cube span x -0.03375..0.045, y -0.045..0.045 at
  the depth 0.9: center (+5.6, 0, +50) mm, sides 78.75 x 90 x 0 mm;
- all 81 points of the cube: center (0, 0, +50) mm, sides 90 x 90 x 0 mm.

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
from unittest import mock

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import capx_sam3_probe_report as report  # noqa: E402
import capx_stack_check_config as check  # noqa: E402

SIZE, FOCAL = 80, 80.0
CAMERA_AT = np.array([0.5, 0.0, 1.0])
CAMERA_DOWN = np.array([0.0, 1.0, 0.0, 0.0])      # half a turn about x: the camera's z points down
HALF = 0.05
RED_AT = np.array([0.5, 0.0, HALF])
GREEN_AT = np.array([0.705, 0.105, HALF])
# The made-up robot base in the simulator's own frame (as in test_capx_truth_report.py).
BASE_AT = np.array([-0.56, 0.0, 0.912])
BASE_QUARTER = np.array([np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5)])
BASE_TURN = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
BASE_BODY, RED_BODY, GREEN_BODY = 0, 2, 3
CAPX_RED = (np.array([0.52, 0.0, 0.05]), np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.11, 0.1, 0.1]))
CAPX_GREEN = (np.array([0.705, 0.105, 0.1]), np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.09, 0.09, 0.0]))


def face(columns, rows) -> np.ndarray:
    mask = np.zeros((SIZE, SIZE), dtype=bool)
    mask[rows[0]:rows[1] + 1, columns[0]:columns[1] + 1] = True
    return mask


RED_FACE, GREEN_FACE = face((36, 44), (36, 44)), face((54, 62), (27, 35))
RED_MASK = face((37, 46), (36, 44))


def render(centers):
    """The depth picture of cubes with the half side HALF at the given
    centers on a table at z = 0, and for each cube the pixels whose ray hits
    it. The depth is the distance along the camera's axis, as in CaP-X's
    depth picture."""
    columns, rows = np.meshgrid(np.arange(SIZE), np.arange(SIZE), indexing="xy")
    # A pixel's ray in the robot-base frame, per meter of depth (the camera's y points to -y, its z down).
    ray = np.stack([(columns - SIZE / 2) / FOCAL, -(rows - SIZE / 2) / FOCAL, -np.ones((SIZE, SIZE))], axis=-1)
    depth = np.full((SIZE, SIZE), CAMERA_AT[2])
    hits = []
    for center in centers:
        with np.errstate(divide="ignore"):
            one, two = (center - HALF - CAMERA_AT) / ray, (center + HALF - CAMERA_AT) / ray
        enter, leave = np.minimum(one, two).max(axis=-1), np.maximum(one, two).min(axis=-1)
        hit = (enter < leave) & (enter < depth)
        depth = np.where(hit, enter, depth)
        hits.append(hit)
    return depth, hits


def axis_box(points: np.ndarray) -> report.Box:
    """Stands in for open3d: the box along the camera's axes around all points."""
    low, high = points.min(axis=0), points.max(axis=0)
    return report.Box((low + high) / 2, np.eye(3), high - low, len(points))


class Scene:
    """The made-up simulator, CaP-X's observation and "SAM 3"."""

    def __init__(self, lifted_in_picture: float = 0.0):
        # lifted_in_picture: how far above their present places the picture (and the stored poses) has the cubes.
        self.lift = lifted_in_picture
        self.base_link_idx = BASE_BODY
        self.asked = []
        world = [BASE_AT, None, BASE_AT + BASE_TURN @ RED_AT, BASE_AT + BASE_TURN @ GREEN_AT]
        quats = [BASE_QUARTER] * 4
        data = types.SimpleNamespace(xpos=world, xquat=quats, body_xpos=world, body_xquat=quats)
        self.robosuite_env = types.SimpleNamespace(
            sim=types.SimpleNamespace(data=data), table_offset=np.array([0.0, 0.0, BASE_AT[2]]),
            cubeA_body_id=RED_BODY, cubeB_body_id=GREEN_BODY, cube_A_length=HALF, cube_B_length=HALF)
        depth, (self.red_seen, self.green_seen) = render([RED_AT + [0, 0, self.lift], GREEN_AT + [0, 0, self.lift]])
        self.rgb = np.zeros((SIZE, SIZE, 3), dtype=np.uint8)
        self.rgb[self.red_seen], self.rgb[self.green_seen] = (200, 0, 0), (0, 200, 0)
        # The stored orientation is not the cube's (CaP-X reads robosuite's x, y, z, w as w, x, y, z); the report
        # must not use it.
        stored = [np.concatenate([at + [0, 0, self.lift], [0, 0, 0.6, 0.8]]).astype(np.float32)
                  for at in (RED_AT, GREEN_AT)]
        self.observation = {
            "robot0_robotview": {"images": {"rgb": self.rgb, "depth": depth[:, :, None]},
                                 "intrinsics": np.array([[FOCAL, 0, SIZE / 2], [0, FOCAL, SIZE / 2], [0, 0, 1]]),
                                 "pose": np.concatenate([CAMERA_AT, CAMERA_DOWN])},
            "cube_poses": {"primary": stored[0], "secondary": stored[1]}}
        self.sam3_seg_fn = self.segment

    def get_observation(self):
        return self.observation

    def segment(self, image, text_prompt):
        self.asked.append((text_prompt, image))
        best = RED_MASK if text_prompt == "red cube" else self.green_seen
        # The best mask is not the first of the list, as SAM 3's server may return it.
        return [{"mask": np.zeros((SIZE, SIZE), dtype=bool), "score": 0.02},
                {"mask": best, "score": 0.9},
                {"mask": np.ones((SIZE, SIZE), dtype=bool), "score": 0.1}]

    def get_object_pose(self, name, return_bbox_extent=False):
        assert return_bbox_extent
        return CAPX_RED if name == "red cube" else CAPX_GREEN


def write_record(scene: Scene, folder: str, stage: str = "start-fresh", names='("red cube", "green cube")') -> str:
    """Runs the helper as CaP-X runs a program; returns what it printed."""
    program = check.SAM3_PROBE_HELPER + check.sam3_probe_line(stage, names) + "\n"
    space = {"env": scene, "get_object_pose": scene.get_object_pose}
    output = io.StringIO()
    with mock.patch.dict(os.environ, {check.SAM3_PROBE_FOLDER_VARIABLE: folder}), contextlib.redirect_stdout(output):
        exec(compile(program, "program", "exec"), space, space)
    return output.getvalue()


class WithFolder(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.folder, True)

    def record(self, scene: Scene | None = None, **more):
        printed = write_record(scene or Scene(), self.folder, **more)
        path = printed.split(" saved ")[1].strip()
        return np.load(path), path


class HelperTest(WithFolder):
    def test_it_writes_one_record_with_three_answers_per_cube_for_the_same_picture(self):
        scene = Scene()
        printed = write_record(scene, self.folder)
        files = os.listdir(self.folder)
        self.assertEqual(len(files), 1)
        self.assertTrue(files[0].startswith(check.SAM3_PROBE_FILE_START) and files[0].endswith("-start-fresh.npz"))
        self.assertEqual(printed, f"{check.SAM3_PROBE_MARK} start-fresh saved {os.path.join(self.folder, files[0])}\n")
        self.assertEqual([name for name, _ in scene.asked], ["red cube"] * 3 + ["green cube"] * 3)
        self.assertEqual(check.SAM3_PROBE_REPEATS, 3)
        for _, image in scene.asked:
            self.assertIs(image, scene.rgb)
        record = np.load(os.path.join(self.folder, files[0]))
        self.assertEqual(str(record["stage"]), "start-fresh")
        self.assertEqual(list(record["names"]), ["red", "green"])
        self.assertEqual(record["red_masks"].shape, (3, SIZE, SIZE))
        for mask in record["red_masks"]:
            np.testing.assert_array_equal(mask, RED_MASK)     # the mask with the highest score, not the first
        np.testing.assert_array_equal(record["green_masks"][2], scene.green_seen)
        np.testing.assert_allclose(record["red_scores"], [[0.9, 0.1, 0.02, 0.0, 0.0]] * 3)
        self.assertEqual(list(record["red_counts"]), [3, 3, 3])
        self.assertEqual(record["red_seconds"].shape, (3,))
        np.testing.assert_allclose(record["red_capx_pos"], CAPX_RED[0])
        np.testing.assert_allclose(record["green_capx_extent"], CAPX_GREEN[2])
        np.testing.assert_array_equal(record["rgb"], scene.rgb)
        self.assertEqual(record["depth"].shape, (SIZE, SIZE))
        np.testing.assert_allclose(record["red_pos"], BASE_AT + BASE_TURN @ RED_AT)
        np.testing.assert_allclose(record["base_quat"], BASE_QUARTER)
        self.assertEqual(float(record["red_half"]), HALF)
        self.assertEqual(float(record["table_height"]), BASE_AT[2])
        np.testing.assert_allclose(record["green_stored"][:3], GREEN_AT)

    def test_one_cube_alone_can_be_recorded(self):
        record, _ = self.record(stage="red-in-hand", names='("green cube",)')
        self.assertEqual(list(record["names"]), ["green"])
        self.assertNotIn("red_masks", record.files)
        self.assertIn("red_pos", record.files)     # the simulator's side holds both cubes all the same

    def test_without_the_folder_variable_or_without_a_sam3_answer_the_program_stops(self):
        program = check.SAM3_PROBE_HELPER + check.sam3_probe_line("end", check.SAM3_PROBE_BOTH) + "\n"
        scene = Scene()
        space = {"env": scene, "get_object_pose": scene.get_object_pose}
        with mock.patch.dict(os.environ), contextlib.redirect_stdout(io.StringIO()):
            os.environ.pop(check.SAM3_PROBE_FOLDER_VARIABLE, None)
            with self.assertRaises(KeyError):
                exec(compile(program, "program", "exec"), space, space)
        scene.sam3_seg_fn = lambda image, text_prompt: []
        with mock.patch.dict(os.environ, {check.SAM3_PROBE_FOLDER_VARIABLE: self.folder}):
            with self.assertRaises(ValueError), contextlib.redirect_stdout(io.StringIO()):
                exec(compile(program, "program", "exec"), space, space)
        self.assertEqual(os.listdir(self.folder), [])


class GeometryTest(unittest.TestCase):
    def test_turn(self):
        np.testing.assert_allclose(report.turn([1, 0, 0, 0]), np.eye(3))
        np.testing.assert_allclose(report.turn(BASE_QUARTER), BASE_TURN, atol=1e-12)
        np.testing.assert_allclose(report.turn(CAMERA_DOWN), np.diag([1.0, -1.0, -1.0]), atol=1e-12)

    def test_picture_points_follow_capx_formula_row_by_row(self):
        intrinsics = np.array([[2.0, 0, 1.0], [0, 4.0, 0.5], [0, 0, 1]])
        points = report.picture_points(np.array([[1.0, 2.0], [3.0, 4.0]]), intrinsics)
        # pixel (column, row): (0, 0), (1, 0), (0, 1), (1, 1)
        np.testing.assert_allclose(points, [[-0.5, -0.125, 1.0], [0.0, -0.25, 2.0], [-1.5, 0.375, 3.0], [0.0, 0.5, 4.0]])

    def test_the_chosen_points_are_the_masked_ones_and_capx_indexing_is_kept_when_a_depth_is_missing(self):
        points = np.array([[0.0, 0.0, 1.0], [0.1, 0.0, 1.0], [0.2, 0.0, 1.0], [0.3, 0.0, 1.0]])
        mask = np.array([[False, True], [False, True]])
        np.testing.assert_allclose(report.chosen_points(points, mask), points[[1, 3]])
        # A pixel whose depth is not a number is dropped from both lists, so the rest still fits.
        holed = points.copy()
        holed[0] = np.nan
        np.testing.assert_allclose(report.chosen_points(holed, mask), points[[1, 3]])
        # A pixel whose depth is a number but out of range is dropped from the point list only:
        # CaP-X's index then picks the points one place further on (control.py:172 against depth_utils.py:97-103).
        near = points.copy()
        near[0, 2] = 0.001
        np.testing.assert_allclose(report.chosen_points(near, np.array([[False, True], [False, False]])), points[[2]])

    def test_what_points_lie_on(self):
        red, green = report.Cube(RED_AT, np.eye(3), HALF), report.Cube(GREEN_AT, np.eye(3), HALF)
        points = np.array([
            [0.5, 0.0, 0.1], [0.549, 0.0, 0.099],              # the red cube's upper face
            [0.551, 0.0, 0.05], [0.45, 0.02, 0.01],            # its sides (one 1 mm outside: within the band)
            [0.7, 0.1, 0.1],                                   # the green cube
            [0.6, 0.0, 0.0], [0.8, 0.0, 0.002],                # the table
            [0.5, 0.0, 0.3], [0.553, 0.0, 0.05],               # elsewhere (above; 3 mm outside the cube)
        ])
        got = report.parts(points, red, green, table_z=0.0)
        self.assertEqual(got[:5], (2, 2, 1, 2, 2))
        self.assertAlmostEqual(got.farthest_table_mm, 300.0)
        # A cube turned a quarter about z holds the same points.
        self.assertEqual(report.parts(points, report.Cube(RED_AT, BASE_TURN, HALF), green, 0.0)[:5], (2, 2, 1, 2, 2))
        self.assertEqual(report.parts(points[:5], red, green, 0.0).farthest_table_mm, 0.0)

    def test_the_angle_of_the_third_side(self):
        upright = report.Box(np.zeros(3), np.diag([1.0, -1.0, -1.0]), np.ones(3), 1)
        lying = report.Box(np.zeros(3), np.array([[0.0, 0, 1], [0, 1, 0], [-1, 0, 0]]), np.ones(3), 1)
        self.assertAlmostEqual(report.tilt_degrees(upright), 0.0)
        self.assertAlmostEqual(report.tilt_degrees(lying), 90.0)


class AnalyseTest(WithFolder):
    def test_the_made_up_picture_shows_what_the_text_above_says(self):
        scene = Scene()
        np.testing.assert_array_equal(scene.red_seen, RED_FACE)
        depth = scene.observation["robot0_robotview"]["images"]["depth"][:, :, 0]
        np.testing.assert_allclose(depth[RED_FACE], 0.9)
        # The green cube: its upper face and, beside it, a strip of the side that faces the camera.
        np.testing.assert_allclose(depth[GREEN_FACE], 0.9)
        self.assertTrue((scene.green_seen & GREEN_FACE).sum() == 81 and scene.green_seen.sum() > 81)
        beside = scene.green_seen & ~GREEN_FACE
        self.assertTrue(((depth[beside] > 0.9) & (depth[beside] < 1.0)).all())
        np.testing.assert_allclose(depth[~scene.red_seen & ~scene.green_seen], 1.0)

    def test_the_red_cube_by_hand(self):
        scene = Scene()
        seen = 81 + int(scene.green_seen.sum())
        record, _ = self.record(scene)
        result = report.analyse(record, "red", axis_box)
        self.assertEqual(result["shown"], "simulator")
        self.assertEqual((result["on_simulator"], result["on_stored"]), (seen, seen))
        self.assertEqual((result["usable_depth"], result["pixels"]), (SIZE * SIZE, SIZE * SIZE))
        self.assertEqual(result["counts"], [3, 3, 3])
        self.assertEqual(result["best"], [0.9] * 3)
        self.assertEqual(result["second"], [0.1] * 3)
        self.assertEqual(result["mask_pixels"], [90, 90, 90])
        self.assertEqual(result["differing"], [0, 0])
        self.assertEqual(result["parts"][:5], (72, 0, 0, 18, 0))
        self.assertAlmostEqual(result["parts"].farthest_table_mm, 90.14, places=2)
        self.assertEqual((result["cube_pixels"], result["cube_pixels_in_mask"]), (81, 72))
        rows = {label: (error, sides, tilt, note) for label, error, sides, tilt, note in result["rows"]}
        np.testing.assert_allclose(rows["CaP-X's printed answer"][0], [20, 0, 0], atol=1e-9)
        np.testing.assert_allclose(rows["CaP-X's printed answer"][1], [110, 100, 100])
        for index in (1, 2, 3):
            error, sides, tilt, note = rows[f"the box around the points of mask {index} (CaP-X's method)"]
            np.testing.assert_allclose(error, [20.625, 0, 0], atol=1e-9)
            np.testing.assert_allclose(sides, [108.75, 100, 100])
            self.assertAlmostEqual(tilt, 0.0)
            self.assertEqual(note, "90 of 90 points kept")
        error, sides, _, note = rows["the box around only mask 1's points on the cube"]
        np.testing.assert_allclose(error, [5.625, 0, 50], atol=1e-9)
        np.testing.assert_allclose(sides, [78.75, 90, 0], atol=1e-9)
        self.assertEqual(note, "72 of 72 points kept")
        error, sides, _, note = rows["the box around all of the cube's points in the picture"]
        np.testing.assert_allclose(error, [0, 0, 50], atol=1e-9)
        np.testing.assert_allclose(sides, [90, 90, 0], atol=1e-9)
        self.assertEqual(note, "81 of 81 points kept")
        # The cube stands along the base's axes, as the camera does, so the boxes along its own axes are the same.
        error, sides, tilt, note = rows["along the cube's own axes, mask 1's points"]
        np.testing.assert_allclose(error, [20.625, 0, 0], atol=1e-9)
        np.testing.assert_allclose(sides, [108.75, 100, 100])
        self.assertAlmostEqual(tilt, 0.0)
        self.assertEqual(note, "all 90 points")
        error, sides, _, note = rows["along the cube's own axes, all of the cube's points"]
        np.testing.assert_allclose(error, [0, 0, 50], atol=1e-9)
        np.testing.assert_allclose(sides, [90, 90, 0], atol=1e-9)
        self.assertEqual(note, "all 81 points")
        self.assertEqual(len(result["rows"]), 8)

    def test_a_box_along_the_cubes_own_axes_follows_a_turned_cube(self):
        # A cube turned 45 degrees about z, with points at its four upper corners and one foot corner.
        turned = np.array([[np.sqrt(0.5), -np.sqrt(0.5), 0.0], [np.sqrt(0.5), np.sqrt(0.5), 0.0], [0.0, 0.0, 1.0]])
        cube = report.Cube(np.array([0.5, 0.1, 0.05]), turned, 0.05)
        corners = np.array([[0.05, 0.05, 0.05], [0.05, -0.05, 0.05], [-0.05, 0.05, 0.05], [-0.05, -0.05, 0.05],
                            [0.05, 0.05, -0.05]])
        box = report.own_axes_box(cube.center + corners @ turned.T, cube)
        np.testing.assert_allclose(box.center, cube.center, atol=1e-12)
        np.testing.assert_allclose(box.sides, [0.1, 0.1, 0.1])
        self.assertEqual(box.kept, 5)
        # The box along the base's axes around the same points is the cube's diagonal wide.
        wide = axis_box(cube.center + corners @ turned.T)
        np.testing.assert_allclose(wide.sides[:2], [0.1 * np.sqrt(2)] * 2)

    def test_the_green_cube_with_a_faultless_mask(self):
        scene = Scene()
        seen = int(scene.green_seen.sum())
        record, _ = self.record(scene)
        result = report.analyse(record, "green", axis_box)
        # Every mask point is on the cube, 81 of them on its upper face, and the mask holds all the cube's points.
        self.assertEqual(result["parts"][:5], (81, seen - 81, 0, 0, 0))
        self.assertEqual((result["cube_pixels"], result["cube_pixels_in_mask"]), (seen, seen))
        # So the three boxes are one and the same.
        mask_box, on_cube_box, all_box = result["rows"][1], result["rows"][4], result["rows"][5]
        for other in (on_cube_box, all_box, result["rows"][6], result["rows"][7]):
            np.testing.assert_allclose(other[1], mask_box[1], atol=1e-9)
            np.testing.assert_allclose(other[2], mask_box[2], atol=1e-9)
        np.testing.assert_allclose(result["rows"][0][1], [0, 0, 50], atol=1e-9)

    def test_a_picture_older_than_the_simulator_is_measured_against_the_stored_places(self):
        scene = Scene(lifted_in_picture=0.01)
        record, _ = self.record(scene)
        result = report.analyse(record, "red", axis_box)
        self.assertEqual(result["shown"], "stored")
        # The upper faces lie 10 mm above where the simulator has the cubes' upper sides: only points of the
        # green cube's sides are still on a cube as the simulator has it.
        self.assertEqual(result["on_stored"], 81 + int(scene.green_seen.sum()))
        self.assertLess(result["on_simulator"], int(scene.green_seen.sum()) - 81 + 1)
        np.testing.assert_allclose(result["stored_minus_simulator_mm"], [0, 0, 10], atol=1e-4)
        self.assertEqual(result["parts"][:5], (72, 0, 0, 18, 0))
        # Against the stored place the cube's own points give the same +50 mm as in the present picture.
        np.testing.assert_allclose(result["rows"][-1][1], [0, 0, 50], atol=1e-4)
        text = "\n".join(report.lines_of(result))
        self.assertIn(f"picture: older than the simulator's state. {result['on_stored']} of its points lie on the two "
                      f"cubes where the observation stored them, {result['on_simulator']} where the simulator has "
                      "them now; measured against the stored places.", text)
        self.assertRegex(text, r"The stored red cube is [+-]0\.0 [+-]0\.0 \+10\.0 mm \(x y z\) from where the "
                               r"simulator has it now")

    def test_too_few_points_get_no_box(self):
        scene = Scene()
        scene.sam3_seg_fn = lambda image, text_prompt: [{"mask": face((70, 75), (70, 75)), "score": 0.5}]
        record, _ = self.record(scene)
        result = report.analyse(record, "red", axis_box)
        self.assertEqual(result["parts"][:5], (0, 0, 0, 36, 0))
        self.assertEqual(result["rows"][4][1:], (None, None, None, "only 0 points, no box"))
        self.assertIn("only 0 points, no box", "\n".join(report.lines_of(result)))


class ReportTest(WithFolder):
    def test_the_lines_of_one_cube(self):
        scene = Scene()
        seen = 81 + int(scene.green_seen.sum())
        record, _ = self.record(scene)
        lines = report.lines_of(report.analyse(record, "red", axis_box))
        self.assertEqual(lines[0], "== start-fresh | red cube")
        self.assertEqual(lines[1], f"picture: shows the simulator's present state ({seen} of its points lie on the two "
                                   f"cubes; with the stored places {seen})")
        self.assertEqual(lines[2], "depth: 6400 of 6400 picture points have a depth")
        self.assertTrue(lines[3].startswith("SAM 3, asked three times with this same picture: masks returned 3 3 3; "
                                            "best score 0.900 0.900 0.900; second score 0.100 0.100 0.100; seconds "))
        self.assertTrue(lines[3].endswith("best mask 90 90 90 pixels; pixels differing from the first mask: 0 0"))
        self.assertEqual(lines[4], "mask 1 holds 90 points: 72 on the cube's upper face, 0 on its sides, 18 on the "
                                   "table, 0 on the other cube, 0 elsewhere; the farthest table point is 90 mm from "
                                   "the cube's center (half side 50 mm); the cube has 81 points in the picture, the "
                                   "mask holds 72 of them")
        self.assertEqual(len(lines), 6 + 8)
        self.assertRegex(lines[12], r"^  along the cube's own axes, mask 1's points +\+20\.6 [+-]0\.0 [+-]0\.0 "
                                    r"\| 109 100 100 \|    0 deg \| all 90 points$")
        self.assertRegex(lines[6], r"^  CaP-X's printed answer +\+20\.0 [+-]0\.0 [+-]0\.0 \| 110 100 100 \|      --$")
        self.assertRegex(lines[7], r"^  the box around the points of mask 1 \(CaP-X's method\) +\+20\.6 [+-]0\.0 [+-]0\.0 "
                                   r"\| 109 100 100 \|    0 deg \| 90 of 90 points kept$")
        self.assertRegex(lines[10], r"^  the box around only mask 1's points on the cube +\+5\.6 [+-]0\.0 \+50\.0 \|")
        self.assertRegex(lines[11], r"^  the box around all of the cube's points in the picture +[+-]0\.0 [+-]0\.0 \+50\.0 \|")

    def test_the_command_reports_every_record_and_writes_a_picture_per_cube(self):
        self.record(stage="start-fresh")
        _, path = self.record(stage="red-in-hand", names='("green cube",)')
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            status = report.main(["capx_sam3_probe_report.py", self.folder], box_of=axis_box)
        self.assertEqual(status, 0)
        text = output.getvalue()
        self.assertEqual(text.count("== start-fresh | "), 2)
        self.assertEqual(text.count("== red-in-hand | green cube"), 1)
        self.assertEqual(text.count("== red-in-hand | red cube"), 0)
        pictures = sorted(name for name in os.listdir(self.folder) if name.endswith(".png"))
        self.assertEqual(len(pictures), 3)
        self.assertIn(os.path.basename(path)[:-4] + "-green.png", pictures)

    def test_the_picture_marks_what_the_mask_adds_and_what_it_misses(self):
        path = os.path.join(self.folder, "marked.png")
        rgb = np.zeros((SIZE, SIZE, 3), dtype=np.uint8)
        rgb[RED_FACE] = (200, 0, 0)
        report.write_overlay(rgb, RED_MASK, RED_FACE, path)
        picture = np.array(Image.open(path))
        # Rows 24..56 and columns 24..58 are shown (12 pixels around mask and cube), 8 times enlarged, twice side by side.
        self.assertEqual(picture.shape, (33 * 8, (35 + 2 + 35) * 8, 3))

        def shown(column, row, right):
            return tuple(picture[(row - 24) * 8 + 4, ((35 + 2 if right else 0) + column - 24) * 8 + 4])

        self.assertEqual(shown(45, 40, right=True), (255, 0, 255))    # in the mask, beside the cube
        self.assertEqual(shown(36, 40, right=True), (0, 255, 255))    # on the cube, missed by the mask
        self.assertEqual(shown(40, 40, right=True), (200, 0, 0))      # on both: unchanged
        self.assertEqual(shown(45, 40, right=False), (0, 0, 0))       # the left half is the plain picture
        self.assertEqual(shown(36, 40, right=False), (200, 0, 0))

    def test_a_folder_without_records_and_a_wrong_command_are_refused(self):
        for words in ([self.folder], [], [self.folder, "more"]):
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(report.main(["capx_sam3_probe_report.py", *words], box_of=axis_box), 2)
        self.assertEqual(os.listdir(self.folder), [])


if __name__ == "__main__":
    unittest.main()
