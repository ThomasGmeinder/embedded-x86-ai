#!/usr/bin/env python3
"""How much does the box CaP-X fits around a cube's points change when the
points change a little, and which of CaP-X's two steps is it? Reads one record
of a run of the kind measure-sam3 (see capx_sam3_probe_report.py). CaP-X drops
outlying points and then lets open3d fit a box around the rest
(capx/integrations/franka/control.py:243-248). For each cube of the record
this script prints five groups of lines:

1. CaP-X's whole method around the points of SAM 3's first mask: twice
   unchanged (is it repeatable?), with every point moved at random by 0.001 mm
   and by 0.1 mm (five draws each), and with the mask made one pixel smaller
   and one pixel larger all around.
2. The dropping alone: how many points it keeps for the unmoved points and
   for five draws moved by 0.001 mm, and how many points are kept in one and
   not in the other.
3. The box fit alone: the outlying points are dropped once, from the unmoved
   points; the points that are left are moved by 0.001 mm (five draws) and the
   box is fitted without dropping again.
4. No fit at all: the box along the axes of the robot's base around those
   same points (unmoved and the same five draws). Its third side is the
   vertical one.
5. open3d's other fit, get_minimal_oriented_bounding_box, around those same
   points, when this open3d has it.
6. open3d's fit rebuilt by hand from its own description ("the PCA of the
   convex hull"): the points of the convex hull (from open3d), how far they
   spread along their three principal axes, the box along those axes, and
   how far its sides are from the sides open3d's fit gives. When the three
   spreads are nearly equal, the points have no direction of their own and
   the axes are decided by the last digits.

A line of the groups 1 and 3 to 5 holds the box's center minus the cube's center (x y z, mm, in the
robot-base frame), its three sides (mm) and the angle of its third side from
the vertical; each group ends with the range over its lines. The script also
prints open3d's version and its own description of the box fit.

Usage (inside the CaP-X image, which has open3d and scipy):
  capx_sam3_box_sensitivity.py <record .npz>
"""

from __future__ import annotations

import sys
from typing import Callable, NamedTuple, Optional

import numpy as np

import capx_sam3_probe_report as report

MOVES = ((1e-6, "0.001 mm"), (1e-4, "0.1 mm"))


class Methods(NamedTuple):
    whole: Callable               # CaP-X's method: camera-frame points -> Box
    drop: Callable                # points -> the indexes of the points CaP-X keeps
    fit: Callable                 # points -> Box: the box fit alone
    minimal: Optional[Callable]   # points -> Box: open3d's other fit, or None
    hull: Optional[Callable]      # points -> the indexes of the points of their convex hull, or None


def open3d_methods() -> Methods:
    import open3d as o3d

    def cloud_of(points):
        cloud = o3d.geometry.PointCloud()
        cloud.points = o3d.utility.Vector3dVector(points)
        return cloud

    def box_of(found, count):
        return report.Box(np.asarray(found.center), np.asarray(found.R), np.asarray(found.extent), count)

    def drop(points):
        return np.asarray(cloud_of(points).remove_statistical_outlier(
            nb_neighbors=report.OUTLIER_NEIGHBORS, std_ratio=report.OUTLIER_RATIO)[1])

    def fit(points):
        return box_of(cloud_of(points).get_oriented_bounding_box(), len(points))

    minimal = None
    if hasattr(o3d.geometry.PointCloud, "get_minimal_oriented_bounding_box"):
        def minimal(points):
            return box_of(cloud_of(points).get_minimal_oriented_bounding_box(), len(points))
    def hull(points):
        return np.asarray(cloud_of(points).compute_convex_hull()[1])

    return Methods(report.open3d_box, drop, fit, minimal, hull)


def pca_box(points: np.ndarray):
    """The box along the principal axes of the points (largest spread first),
    and the points' spread (standard deviation) along each of those axes."""
    mean = points.mean(axis=0)
    centered = points - mean
    values, vectors = np.linalg.eigh(centered.T @ centered / len(points))
    order = np.argsort(values)[::-1]
    axes = vectors[:, order]
    own = centered @ axes
    low, high = own.min(axis=0), own.max(axis=0)
    return report.Box(mean + axes @ ((low + high) / 2), axes, high - low, len(points)), np.sqrt(values[order])


def base_axes_box_of(camera_pose: np.ndarray) -> Callable:
    """A box function for report.box_in_base that fits nothing: the box along
    the robot base's axes around the points."""
    rotation = report.turn(camera_pose[3:])

    def box(points_camera: np.ndarray) -> report.Box:
        in_base = points_camera @ rotation.T
        low, high = in_base.min(axis=0), in_base.max(axis=0)
        # box_in_base turns center and axes from the camera's frame into the base's.
        return report.Box(rotation.T @ ((low + high) / 2), rotation.T, high - low, len(points_camera))

    return box


class Measured(NamedTuple):
    groups: list       # (title, [(label, error mm, sides mm, tilt degrees), ...])
    kept: list         # the dropping alone: (label, points kept, points kept in one and not in the other)
    points: int        # the mask's points
    hull: list         # (label, hull points, of them in the unmoved hull, spreads mm, sides mm, difference mm)


def measure(record, tag: str, methods: Methods, draws: int = 5) -> Measured:
    from scipy import ndimage

    scene = report.scene_of(record)
    target, pose = scene.cubes[tag], record["camera_pose"]
    mask = record[tag + "_masks"][0].astype(bool)
    points = report.chosen_points(scene.camera_points, mask)
    rng = np.random.default_rng(0)

    def row(label, chosen, box_of):
        box = report.box_in_base(chosen, pose, box_of)
        return (label, (box.center - target.center) * 1000, box.sides * 1000, report.tilt_degrees(box))

    whole = [row("the mask's points", points, methods.whole), row("the same points again", points, methods.whole)]
    for spread, name in MOVES:
        for draw in range(draws):
            whole.append(row(f"every point moved by {name}, draw {draw + 1}",
                             points + rng.normal(0, spread, points.shape), methods.whole))
    whole.append(row("the mask one pixel smaller",
                     report.chosen_points(scene.camera_points, ndimage.binary_erosion(mask)), methods.whole))
    whole.append(row("the mask one pixel larger",
                     report.chosen_points(scene.camera_points, ndimage.binary_dilation(mask)), methods.whole))

    spread, name = MOVES[0]
    indexes = methods.drop(points)
    kept = [("the mask's points", len(indexes), 0)]
    for draw in range(draws):
        other = methods.drop(points + rng.normal(0, spread, points.shape))
        kept.append((f"every point moved by {name}, draw {draw + 1}", len(other), len(np.setxor1d(indexes, other))))

    left = points[indexes]
    moved = [(f"moved by {name}, draw {draw + 1}", left + rng.normal(0, spread, left.shape)) for draw in range(draws)]
    cases = [("the points left after the dropping", left)] + moved
    groups = [("1. CaP-X's whole method (drop outlying points, then fit the box)", whole),
              ("3. the box fit alone, around the points left after dropping once", [row(*case, methods.fit) for case in cases]),
              ("4. no fit: the box along the robot base's axes around the same points",
               [row(*case, base_axes_box_of(pose)) for case in cases])]
    if methods.minimal is not None:
        groups.append(("5. open3d's get_minimal_oriented_bounding_box around the same points",
                       [row(*case, methods.minimal) for case in cases]))
    hull = []
    if methods.hull is not None:
        unmoved = methods.hull(left)
        for label, chosen in cases:
            indexes = methods.hull(chosen)
            box, spreads = pca_box(chosen[indexes])
            difference = np.abs(np.sort(box.sides) - np.sort(methods.fit(chosen).sides)).max()
            hull.append((label, len(indexes), len(np.intersect1d(indexes, unmoved)), spreads * 1000,
                         box.sides * 1000, float(difference) * 1000))
    return Measured(groups, kept, len(points), hull)


def range_line(rows) -> str:
    errors, sides = np.array([row[1] for row in rows]), np.array([row[2] for row in rows])
    tilts = [row[3] for row in rows]
    return ("  range: center x {:+.1f} to {:+.1f}, y {:+.1f} to {:+.1f}, z {:+.1f} to {:+.1f} mm; "
            "sides {:.0f} to {:.0f}, {:.0f} to {:.0f}, {:.0f} to {:.0f} mm; angle {:.0f} to {:.0f} deg".format(
                errors[:, 0].min(), errors[:, 0].max(), errors[:, 1].min(), errors[:, 1].max(),
                errors[:, 2].min(), errors[:, 2].max(), sides[:, 0].min(), sides[:, 0].max(),
                sides[:, 1].min(), sides[:, 1].max(), sides[:, 2].min(), sides[:, 2].max(), min(tilts), max(tilts)))


def lines_of(tag: str, measured: Measured) -> list[str]:
    out = [f"== {tag} cube, {measured.points} points in SAM 3's mask: center minus the cube's center (x y z, mm) | "
           "sides (mm) | third side's angle from the vertical"]

    def group(title, rows):
        out.append(title)
        for label, error, sides, tilt in rows:
            out.append(f"  {label:<42} {report._numbers(error):>18} | {report._numbers(sides, '{:.0f}'):>11} | "
                       f"{tilt:4.0f} deg")
        out.append(range_line(rows))

    group(*measured.groups[0])
    out.append("2. the dropping alone: points kept | kept in one and not in the other, against the unmoved points")
    for label, count, differing in measured.kept:
        out.append(f"  {label:<42} {count:6d} | {differing}")
    for title, rows in measured.groups[1:]:
        group(title, rows)
    if measured.hull:
        out.append("6. open3d's fit rebuilt by hand: points of the convex hull | of them also in the unmoved points' hull "
                   "| their spread along their three principal axes (mm) | sides of the box along those axes (mm) | "
                   "largest difference to the sides of open3d's fit (mm)")
        for label, count, shared, spreads, sides, difference in measured.hull:
            out.append(f"  {label:<42} {count:5d} | {shared:5d} | {report._numbers(spreads, '{:.2f}'):>17} | "
                       f"{report._numbers(sides, '{:.0f}'):>11} | {difference:.3f}")
    return out


def main(argv: list[str], methods: Optional[Methods] = None) -> int:
    if len(argv) != 2:
        print(__doc__.strip().split("Usage")[1].strip(" :\n"))
        return 2
    if methods is None:
        import open3d as o3d

        print(f"open3d {o3d.__version__}; its description of get_oriented_bounding_box:")
        print(o3d.geometry.PointCloud.get_oriented_bounding_box.__doc__)
        methods = open3d_methods()
    record = np.load(argv[1])
    print(f"record {argv[1]}, stage {record['stage']}")
    for tag in (str(name) for name in record["names"]):
        for line in lines_of(tag, measure(record, tag, methods)):
            print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
