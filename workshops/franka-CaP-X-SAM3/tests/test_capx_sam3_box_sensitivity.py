"""Tests of scripts/capx_sam3_box_sensitivity.py with the made-up scene of
test_capx_sam3_probe_report.py (a camera straight above a red cube of side
100 mm; the red "SAM 3" mask is the pixel columns 37..46 and rows 36..44, of
which columns 45 and 46 are table). In place of open3d: the dropping keeps
every point but the last one, and the box fit is the box along the camera's
axes. They prove:
- the first group runs CaP-X's whole method around the mask's points, twice
  unchanged, five times with every point moved by 0.001 mm and by 0.1 mm, and
  with the mask one pixel smaller and larger, with the numbers worked out by
  hand below;
- the second group counts what the dropping keeps and how its choice differs
  from the unmoved points';
- the third and fourth group take the points left after one dropping, and the
  box along the robot base's axes around them is the hand-made one;
- open3d's other fit is a fifth group only when it is there;
- a wrong command is refused.

By hand (a pixel's x is (column - 40) / 80 times its depth, 0.9 on the cube's
upper face and 1.0 on the table; the cube's center is straight below the
camera at the depth 0.95):
- the mask: x from -0.03375 (column 37, face) to 0.075 (column 46, table), y
  +-0.05 (rows 36 and 44 on the table), so the center is +20.625 mm in x and
  the sides are 108.75 x 100 x 100 mm;
- one pixel smaller (columns 38..45, rows 37..43): x -0.0225..0.0625, y
  +-0.0375: center +20 mm, sides 85 x 75 x 100 mm;
- one pixel larger (the same and one pixel more on each side, without the
  four corners): x -0.045 (column 36, face) to 0.0875 (column 47, table), y
  +-0.0625: center +21.25 mm, sides 132.5 x 125 x 100 mm;
- without the mask's last point (column 46, row 44: x 0.075, y -0.05 in the
  robot-base frame) the box is the same, because other points lie as far out.

Run: python3 -m unittest discover -s workshops/franka-CaP-X-SAM3/tests -v
"""

import contextlib
import io
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import capx_sam3_box_sensitivity as sensitivity  # noqa: E402
import capx_sam3_probe_report as report  # noqa: E402
from test_capx_sam3_probe_report import WithFolder, axis_box  # noqa: E402


def all_but_the_last(points):
    return np.arange(len(points) - 1)


STAND_INS = sensitivity.Methods(axis_box, all_but_the_last, axis_box, None, None)


class MeasureTest(WithFolder):
    def measured(self, methods=STAND_INS):
        record, path = self.record()
        return sensitivity.measure(record, "red", methods), path

    def test_the_whole_method_by_hand(self):
        measured, _ = self.measured()
        self.assertEqual(measured.points, 90)
        title, rows = measured.groups[0]
        self.assertEqual(title, "1. CaP-X's whole method (drop outlying points, then fit the box)")
        self.assertEqual([row[0] for row in rows],
                         ["the mask's points", "the same points again"]
                         + [f"every point moved by 0.001 mm, draw {n}" for n in range(1, 6)]
                         + [f"every point moved by 0.1 mm, draw {n}" for n in range(1, 6)]
                         + ["the mask one pixel smaller", "the mask one pixel larger"])
        for row in rows[:2]:
            np.testing.assert_allclose(row[1], [20.625, 0, 0], atol=1e-9)
            np.testing.assert_allclose(row[2], [108.75, 100, 100])
            self.assertAlmostEqual(row[3], 0.0)
        # A move of 0.001 mm changes the stand-in box by a few thousandths of a millimeter, and it does change it.
        for row in rows[2:7]:
            np.testing.assert_allclose(row[1], [20.625, 0, 0], atol=0.01)
            np.testing.assert_allclose(row[2], [108.75, 100, 100], atol=0.01)
            self.assertFalse(np.array_equal(row[2], rows[0][2]))
        for row in rows[7:12]:
            np.testing.assert_allclose(row[2], [108.75, 100, 100], atol=1.0)
            self.assertGreater(np.abs(row[2] - rows[0][2]).max(), 0.01)
        np.testing.assert_allclose(rows[12][1], [20, 0, 0], atol=1e-9)
        np.testing.assert_allclose(rows[12][2], [85, 75, 100])
        np.testing.assert_allclose(rows[13][1], [21.25, 0, 0], atol=1e-9)
        np.testing.assert_allclose(rows[13][2], [132.5, 125, 100])

    def test_the_dropping_alone_is_counted_against_the_unmoved_points(self):
        measured, _ = self.measured()
        self.assertEqual(measured.kept, [("the mask's points", 89, 0)]
                         + [(f"every point moved by 0.001 mm, draw {n}", 89, 0) for n in range(1, 6)])
        # A dropping that keeps other points for a moved set is counted: here the first half against all.
        calls = []

        def first_all_then_half(points):
            calls.append(len(points))
            return np.arange(len(points)) if len(calls) == 1 else np.arange(len(points) // 2)

        measured, _ = self.measured(sensitivity.Methods(axis_box, first_all_then_half, axis_box, None, None))
        self.assertEqual(measured.kept[0], ("the mask's points", 90, 0))
        self.assertEqual(measured.kept[1][1:], (45, 45))

    def test_the_fit_alone_and_the_box_along_the_bases_axes_take_the_points_left_after_one_dropping(self):
        seen = []

        def fit(points):
            seen.append(len(points))
            return axis_box(points)

        measured, _ = self.measured(sensitivity.Methods(axis_box, all_but_the_last, fit, None, None))
        self.assertEqual(seen, [89] * 6)
        self.assertEqual([title for title, _ in measured.groups],
                         ["1. CaP-X's whole method (drop outlying points, then fit the box)",
                          "3. the box fit alone, around the points left after dropping once",
                          "4. no fit: the box along the robot base's axes around the same points"])
        for _, rows in measured.groups[1:]:
            self.assertEqual([row[0] for row in rows], ["the points left after the dropping"]
                             + [f"moved by 0.001 mm, draw {n}" for n in range(1, 6)])
            np.testing.assert_allclose(rows[0][1], [20.625, 0, 0], atol=1e-9)
            for row in rows[1:]:
                np.testing.assert_allclose(row[1], [20.625, 0, 0], atol=0.01)
        # Along the base's axes the sides are x, y and the vertical one, whatever the camera's axes are.
        np.testing.assert_allclose(measured.groups[2][1][0][2], [108.75, 100, 100])
        self.assertAlmostEqual(measured.groups[2][1][0][3], 0.0)

    def test_the_box_along_the_bases_axes_for_a_camera_that_looks_sideways(self):
        # The camera's z along the base's x, its x along the base's y, its y along the base's z; the camera at (1, 2, 3).
        quarter_turns = np.array([0.5, 0.5, 0.5, 0.5])
        np.testing.assert_allclose(report.turn(quarter_turns), [[0, 0, 1], [1, 0, 0], [0, 1, 0]], atol=1e-12)
        pose = np.concatenate([[1.0, 2.0, 3.0], quarter_turns])
        points = np.array([[0.0, 0.0, 0.0], [0.2, 0.4, 0.6]])       # in the base: (1, 2, 3) and (1.6, 2.2, 3.4)
        box = report.box_in_base(points, pose, sensitivity.base_axes_box_of(pose))
        np.testing.assert_allclose(box.center, [1.3, 2.1, 3.2])
        np.testing.assert_allclose(box.sides, [0.6, 0.2, 0.4])
        np.testing.assert_allclose(box.axes, np.eye(3), atol=1e-12)
        self.assertEqual(box.kept, 2)

    def test_the_other_fit_is_a_fifth_group_when_it_is_there(self):
        measured, _ = self.measured(sensitivity.Methods(axis_box, all_but_the_last, axis_box, axis_box, None))
        self.assertEqual(len(measured.groups), 4)
        self.assertEqual(measured.groups[3][0], "5. open3d's get_minimal_oriented_bounding_box around the same points")
        self.assertEqual(len(measured.groups[3][1]), 6)
        self.assertEqual(measured.hull, [])

    def test_the_box_along_the_principal_axes(self):
        # The eight corners of a block of 4 x 2 x 1 at (10, 20, 30): spreads 2, 1 and 0.5 along x, y and z.
        signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=float)
        box, spreads = sensitivity.pca_box(np.array([10.0, 20.0, 30.0]) + signs * [2.0, 1.0, 0.5])
        np.testing.assert_allclose(spreads, [2.0, 1.0, 0.5])
        np.testing.assert_allclose(box.sides, [4.0, 2.0, 1.0])
        np.testing.assert_allclose(box.center, [10.0, 20.0, 30.0])
        np.testing.assert_allclose(np.abs(box.axes), np.eye(3), atol=1e-12)
        self.assertEqual(box.kept, 8)
        # The eight corners of a cube spread equally along every axis: they have no direction of their own.
        _, spreads = sensitivity.pca_box(signs * 0.5)
        np.testing.assert_allclose(spreads, [0.5, 0.5, 0.5])

    def test_the_fit_rebuilt_by_hand_from_the_hulls_points(self):
        # The stand-in hull: the first 20 of the points; for a moved set the first 10.
        calls = []

        def hull(points):
            calls.append(len(points))
            return np.arange(20 if len(calls) <= 2 else 10)

        measured, _ = self.measured(sensitivity.Methods(axis_box, all_but_the_last, axis_box, None, hull))
        self.assertEqual(calls, [89] * 7)       # once for the unmoved hull, then once per line
        self.assertEqual([line[0] for line in measured.hull], ["the points left after the dropping"]
                         + [f"moved by 0.001 mm, draw {n}" for n in range(1, 6)])
        self.assertEqual([line[1:3] for line in measured.hull], [(20, 20)] + [(10, 10)] * 5)
        # The first 20 points are the mask's first two rows: 10 columns each, 8 on the face and 2 on the table.
        _, _, _, spreads, sides, difference = measured.hull[0]
        self.assertEqual(len(spreads), 3)
        self.assertTrue(spreads[0] >= spreads[1] >= spreads[2])
        # The stand-in fit is the box along the camera's axes around all 89 points, so the sides differ.
        self.assertGreater(difference, 1.0)
        lines = sensitivity.lines_of("red", measured)
        self.assertTrue(lines[40].startswith("6. open3d's fit rebuilt by hand: points of the convex hull | "))
        self.assertRegex(lines[41], r"^  the points left after the dropping +20 \|    20 \| ")
        self.assertEqual(len(lines), 47)


class CommandTest(WithFolder):
    def test_the_lines_of_one_cube(self):
        record, _ = self.record()
        lines = sensitivity.lines_of("red", sensitivity.measure(record, "red", STAND_INS))
        self.assertEqual(lines[0], "== red cube, 90 points in SAM 3's mask: center minus the cube's center (x y z, mm) | "
                                   "sides (mm) | third side's angle from the vertical")
        self.assertEqual(lines[1], "1. CaP-X's whole method (drop outlying points, then fit the box)")
        self.assertRegex(lines[2], r"^  the mask's points +\+20\.6 [+-]0\.0 [+-]0\.0 \| +109 100 100 \|    0 deg$")
        self.assertRegex(lines[14], r"^  the mask one pixel smaller +\+20\.0 [+-]0\.0 [+-]0\.0 \| +85 75 100 \|    0 deg$")
        # The draws moved by 0.1 mm shift the center by up to about 0.1 mm.
        self.assertRegex(lines[16], r"^  range: center x \+20\.0 to \+21\.[23], y -0\.[012] to \+0\.[012], z [+-]0\.[012] "
                                    r"to [+-]0\.[012] mm; sides 85 to 13[23], 75 to 125, 100 to 100 mm; angle 0 to 0 deg$")
        self.assertEqual(lines[17], "2. the dropping alone: points kept | kept in one and not in the other, against the "
                                    "unmoved points")
        self.assertRegex(lines[18], r"^  the mask's points +89 \| 0$")
        self.assertEqual(lines[24], "3. the box fit alone, around the points left after dropping once")
        self.assertEqual(lines[32], "4. no fit: the box along the robot base's axes around the same points")
        self.assertEqual(len(lines), 40)

    def test_the_command_prints_every_cube_of_the_record_and_refuses_a_wrong_command(self):
        _, path = self.record()
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            status = sensitivity.main(["capx_sam3_box_sensitivity.py", path], STAND_INS)
        self.assertEqual(status, 0)
        text = output.getvalue()
        self.assertTrue(text.startswith(f"record {path}, stage start-fresh\n== red cube, 90 points"))
        self.assertEqual(text.count("== green cube, "), 1)
        for words in ([], [path, "more"]):
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(sensitivity.main(["capx_sam3_box_sensitivity.py", *words], STAND_INS), 2)


if __name__ == "__main__":
    unittest.main()
