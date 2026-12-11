#!/usr/bin/env python3
"""Reads the records of a cube stacking run of the kind measure-sam3 and
prints, for every cube in every record, what SAM 3's mask holds and where the
error of CaP-X's cube position comes from.

A record (written by the helper sam3_probe in capx_stack_check_config.py)
holds one picture with its depth picture as CaP-X gives them to SAM 3, the
masks of three SAM 3 calls on that picture, CaP-X's own get_object_pose answer
for it, and where the simulator has both cubes.

How CaP-X gets a cube's position (capx/integrations/franka/control.py:176-182
and :239-277): it keeps SAM 3's mask with the highest score, takes the depth
picture's points under the mask, drops outlying points, lets open3d fit a box
around the rest and returns the box's center, orientation and sides. This
script repeats that with the same open3d calls and changes one thing at a
time:

- the box around the points of SAM 3's mask (what CaP-X does; it must give
  CaP-X's printed answer again, which shows the script computes what CaP-X
  computes);
- the box around only those mask points that lie on the cube;
- the box around all points of the picture that lie on the cube (a mask
  without any fault);
- for the mask's points and for all of the cube's points, a box whose sides
  run along the cube's own axes (taken from the simulator), with no point
  dropped. Nothing is fitted there, so it shows what the points themselves
  cost.

The difference between the first and the second is what the mask's points
beside the cube cost; what is left in the third is what the box fitting costs
on its own; the last two show the same points without the fitting. Which
points lie on the cube is decided from the simulator: a point counts when it
is inside the cube's box grown by 2 mm (so a strip of table of up to 2 mm
around the cube's foot counts too).

A picture can be older than the simulator's state (robosuite hands back what
it stored at its last step). The script counts how many of the picture's
points lie on the cubes where the simulator has them now and where CaP-X's
observation stored them, and measures against the one the picture shows. Of
a stored pose only the position is used, with the orientation the simulator
has now: the stored orientation is wrong, because robosuite stores a cube's
quaternion as x, y, z, w (robosuite/environments/manipulation/stack.py:449-450
and :457-458) and CaP-X reads it as w, x, y, z
(capx/envs/simulators/robosuite_cubes.py:165-169). The first run of this kind
(runs/capx-position-measure-sam3-20261206-001311) showed it: with the stored
orientation only 3046 of a renewed picture's points lay on the cubes, with the
simulator's 5550. So a cube that turned between the picture and the record is
not measured rightly; at the program's start, where the picture is old, the
cubes only fall 1 cm.

All positions are in the robot-base frame (x away from the robot, z up), all
lengths in millimeters. For each cube it also writes a picture
(<record>-<cube>.png): the cube's surroundings enlarged, plain on the left; on
the right the mask's points beside the cube in magenta and the cube's points
the mask misses in cyan.

Usage (inside the CaP-X image, which has open3d):
  capx_sam3_probe_report.py <folder with the sam3-probe-*.npz records>
"""

from __future__ import annotations

import glob
import os
import sys
from typing import NamedTuple

import numpy as np

# CaP-X's settings for dropping outlying points; their one place is the generator.
from capx_stack_check_config import OUTLIER_NEIGHBORS, OUTLIER_RATIO

RECORD_PATTERN = "sam3-probe-*.npz"
CUBE_BAND_M = 0.002    # a point this close to the cube's box counts as on the cube
TABLE_BAND_M = 0.003   # a point this close to the table's height counts as on the table
OTHER = {"red": "green", "green": "red"}


class Cube(NamedTuple):
    center: np.ndarray   # in the robot-base frame
    axes: np.ndarray     # the cube's own axes as columns, in the robot-base frame
    half: float          # half the side


class Box(NamedTuple):
    center: np.ndarray
    axes: np.ndarray
    sides: np.ndarray
    kept: int            # points left after the outlying ones were dropped


def turn(quat_wxyz) -> np.ndarray:
    """The rotation matrix of a unit quaternion given as w, x, y, z."""
    w, x, y, z = (float(v) for v in quat_wxyz)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def picture_points(depth: np.ndarray, intrinsics: np.ndarray) -> np.ndarray:
    """One point per pixel in the camera's frame, row by row, with CaP-X's
    formula (capx/utils/depth_utils.py:80-91)."""
    height, width = depth.shape
    u, v = np.meshgrid(np.arange(width), np.arange(height), indexing="xy")
    z = depth.reshape(-1).astype(np.float64)
    x = (u.reshape(-1) - intrinsics[0, 2]) * z / intrinsics[0, 0]
    y = (v.reshape(-1) - intrinsics[1, 2]) * z / intrinsics[1, 1]
    return np.stack([x, y, z], axis=-1)


def chosen_points(points: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """The points CaP-X takes for a mask, with CaP-X's own indexing: the point
    list holds only points with a usable depth (depth_utils.py:97-105), the
    mask is cut down to the pixels whose depth is a number (control.py:172 and
    :198), and the second indexes the first (control.py:244)."""
    z = points[:, 2]
    usable = ~np.isnan(points).any(axis=1) & ~np.isinf(points).any(axis=1) & (z <= 20.0) & (z >= 0.015)
    is_number = ~np.isnan(z)
    return points[usable][np.where(mask.reshape(-1)[is_number])[0]]


def to_base(points: np.ndarray, camera_pose: np.ndarray) -> np.ndarray:
    """Camera-frame points in the robot-base frame; camera_pose is x, y, z and
    the quaternion w, x, y, z as CaP-X's observation gives it."""
    return points @ turn(camera_pose[3:]).T + camera_pose[:3]


def on_cube(points: np.ndarray, cube: Cube) -> np.ndarray:
    own = (points - cube.center) @ cube.axes
    with np.errstate(invalid="ignore"):
        return (np.abs(own) <= cube.half + CUBE_BAND_M).all(axis=1)


class Parts(NamedTuple):
    top: int        # on the cube, at the height of its upper face
    sides: int      # on the cube, lower
    other: int      # on the other cube
    table: int      # on the table
    elsewhere: int  # anything else (the arm, the gripper)
    farthest_table_mm: float   # the farthest table point, from the cube's center, horizontally


def parts(points: np.ndarray, target: Cube, other: Cube, table_z: float) -> Parts:
    """What a set of points in the robot-base frame lies on."""
    target_hit = on_cube(points, target)
    upper = target_hit & (points[:, 2] >= target.center[2] + target.half - CUBE_BAND_M)
    other_hit = ~target_hit & on_cube(points, other)
    table = ~target_hit & ~other_hit & (np.abs(points[:, 2] - table_z) <= TABLE_BAND_M)
    rest = ~target_hit & ~other_hit & ~table
    farthest = 0.0
    if table.any():
        farthest = float(np.linalg.norm(points[table][:, :2] - target.center[:2], axis=1).max()) * 1000
    return Parts(int(upper.sum()), int((target_hit & ~upper).sum()), int(other_hit.sum()), int(table.sum()),
                 int(rest.sum()), farthest)


def open3d_box(points: np.ndarray) -> Box:
    """CaP-X's box, with its calls (control.py:243-248)."""
    import open3d as o3d

    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points)
    cloud, kept = cloud.remove_statistical_outlier(nb_neighbors=OUTLIER_NEIGHBORS, std_ratio=OUTLIER_RATIO)
    box = cloud.get_oriented_bounding_box()
    return Box(np.asarray(box.center), np.asarray(box.R), np.asarray(box.extent), len(kept))


def box_in_base(points_camera: np.ndarray, camera_pose: np.ndarray, box_of) -> Box:
    """The box around camera-frame points, moved to the robot-base frame as
    CaP-X moves it (control.py:257-264)."""
    box = box_of(points_camera)
    rotation = turn(camera_pose[3:])
    return Box(rotation @ box.center + camera_pose[:3], rotation @ box.axes, box.sides, box.kept)


def tilt_degrees(box: Box) -> float:
    """The angle between the box's third axis and the vertical. CaP-X's
    reference program takes the third side as the cube's height."""
    return float(np.degrees(np.arccos(min(1.0, abs(float(box.axes[2, 2]))))))


def own_axes_box(points_base: np.ndarray, cube: Cube) -> Box:
    """The box whose sides run along the cube's own axes, around points in the
    robot-base frame; no point is dropped and nothing is fitted."""
    own = (points_base - cube.center) @ cube.axes
    low, high = own.min(axis=0), own.max(axis=0)
    return Box(cube.center + cube.axes @ ((low + high) / 2), cube.axes, high - low, len(points_base))


def cubes_of(record, which: str) -> dict[str, Cube]:
    """Both cubes where the simulator has them ("simulator") or where CaP-X's
    observation stored them ("stored"). The stored place comes with the
    simulator's orientation; the stored orientation is not usable (see the
    text at the top)."""
    cubes = {}
    base_turn = turn(record["base_quat"])
    for tag in OTHER:
        axes = base_turn.T @ turn(record[tag + "_quat"])
        if which == "stored":
            center = np.asarray(record[tag + "_stored"][:3], dtype=float)
        else:
            center = base_turn.T @ (record[tag + "_pos"] - record["base_pos"])
        cubes[tag] = Cube(center, axes, float(record[tag + "_half"]))
    return cubes


class Scene(NamedTuple):
    camera_points: np.ndarray   # one per pixel, camera frame
    base_points: np.ndarray     # the same in the robot-base frame
    shown: str                  # "stored" or "simulator": which cube places the picture shows
    on_stored: int              # picture points on the two cubes as stored
    on_simulator: int           # picture points on the two cubes as the simulator has them
    cubes: dict                 # the cubes as the picture shows them
    table_z: float


def scene_of(record) -> Scene:
    camera_points = picture_points(record["depth"], record["intrinsics"])
    base_points = to_base(camera_points, record["camera_pose"])
    counts = {}
    for which in ("stored", "simulator"):
        counts[which] = sum(int(on_cube(base_points, cube).sum()) for cube in cubes_of(record, which).values())
    shown = "stored" if counts["stored"] > counts["simulator"] else "simulator"
    base_turn = turn(record["base_quat"])
    table_z = float((base_turn.T @ (np.array([0.0, 0.0, float(record["table_height"])]) - record["base_pos"]))[2])
    return Scene(camera_points, base_points, shown, counts["stored"], counts["simulator"],
                 cubes_of(record, shown), table_z)


def analyse(record, tag: str, box_of=open3d_box) -> dict:
    """Everything the report says about one cube in one record."""
    scene = scene_of(record)
    target, other = scene.cubes[tag], scene.cubes[OTHER[tag]]
    pose = record["camera_pose"]
    masks = record[tag + "_masks"].astype(bool)
    cube_pixels = on_cube(scene.base_points, target)
    first = masks[0].reshape(-1)

    def error(center):
        return (np.asarray(center, dtype=float) - target.center) * 1000

    rows = [("CaP-X's printed answer", error(record[tag + "_capx_pos"]),
             np.asarray(record[tag + "_capx_extent"], dtype=float) * 1000, None, None)]
    for index, mask in enumerate(masks):
        chosen = chosen_points(scene.camera_points, mask)
        box = box_in_base(chosen, pose, box_of)
        rows.append((f"the box around the points of mask {index + 1} (CaP-X's method)", error(box.center),
                     box.sides * 1000, tilt_degrees(box), f"{box.kept} of {len(chosen)} points kept"))
    chosen = chosen_points(scene.camera_points, masks[0])
    chosen_on = chosen[on_cube(to_base(chosen, pose), target)]
    for label, points in (("the box around only mask 1's points on the cube", chosen_on),
                          ("the box around all of the cube's points in the picture", scene.camera_points[cube_pixels])):
        if len(points) < 30:
            rows.append((label, None, None, None, f"only {len(points)} points, no box"))
            continue
        box = box_in_base(points, pose, box_of)
        rows.append((label, error(box.center), box.sides * 1000, tilt_degrees(box),
                     f"{box.kept} of {len(points)} points kept"))
    for label, points in (("along the cube's own axes, mask 1's points", chosen),
                          ("along the cube's own axes, all of the cube's points", scene.camera_points[cube_pixels])):
        if len(points) == 0:
            rows.append((label, None, None, None, "no points, no box"))
            continue
        box = own_axes_box(to_base(points, pose), target)
        rows.append((label, error(box.center), box.sides * 1000, tilt_degrees(box), f"all {box.kept} points"))
    simulator = cubes_of(record, "simulator")[tag]
    return {
        "stage": str(record["stage"]), "tag": tag, "shown": scene.shown,
        "on_stored": scene.on_stored, "on_simulator": scene.on_simulator,
        "stored_minus_simulator_mm": (cubes_of(record, "stored")[tag].center - simulator.center) * 1000,
        "usable_depth": int((~np.isnan(scene.camera_points).any(axis=1)).sum()), "pixels": len(scene.camera_points),
        "counts": [int(v) for v in record[tag + "_counts"]],
        "best": [float(v) for v in record[tag + "_scores"][:, 0]],
        "second": [float(v) for v in record[tag + "_scores"][:, 1]],
        "seconds": [float(v) for v in record[tag + "_seconds"]],
        "mask_pixels": [int(mask.sum()) for mask in masks],
        "differing": [int((mask != masks[0]).sum()) for mask in masks[1:]],
        "parts": parts(to_base(chosen, pose), target, other, scene.table_z),
        "half_mm": target.half * 1000,
        "cube_pixels": int(cube_pixels.sum()), "cube_pixels_in_mask": int((cube_pixels & first).sum()),
        "rows": rows,
        "mask": masks[0], "cube_mask": cube_pixels.reshape(masks[0].shape),
    }


def _numbers(values, form="{:+.1f}") -> str:
    return " ".join(form.format(float(v)) for v in values)


def lines_of(result: dict) -> list[str]:
    p = result["parts"]
    out = [f"== {result['stage']} | {result['tag']} cube"]
    if result["shown"] == "stored":
        out.append(f"picture: older than the simulator's state. {result['on_stored']} of its points lie on the two cubes "
                   f"where the observation stored them, {result['on_simulator']} where the simulator has them now; "
                   f"measured against the stored places. The stored {result['tag']} cube is "
                   f"{_numbers(result['stored_minus_simulator_mm'])} mm (x y z) from where the simulator has it now")
    else:
        out.append(f"picture: shows the simulator's present state ({result['on_simulator']} of its points lie on the "
                   f"two cubes; with the stored places {result['on_stored']})")
    out.append(f"depth: {result['usable_depth']} of {result['pixels']} picture points have a depth")
    out.append("SAM 3, asked three times with this same picture: "
               f"masks returned {_numbers(result['counts'], '{:.0f}')}; "
               f"best score {_numbers(result['best'], '{:.3f}')}; second score {_numbers(result['second'], '{:.3f}')}; "
               f"seconds {_numbers(result['seconds'], '{:.2f}')}; "
               f"best mask {_numbers(result['mask_pixels'], '{:.0f}')} pixels; "
               f"pixels differing from the first mask: {_numbers(result['differing'], '{:.0f}')}")
    out.append(f"mask 1 holds {result['mask_pixels'][0]} points: {p.top} on the cube's upper face, {p.sides} on its "
               f"sides, {p.table} on the table, {p.other} on the other cube, {p.elsewhere} elsewhere; the farthest "
               f"table point is {p.farthest_table_mm:.0f} mm from the cube's center (half side {result['half_mm']:.0f} mm); "
               f"the cube has {result['cube_pixels']} points in the picture, the mask holds "
               f"{result['cube_pixels_in_mask']} of them")
    out.append("center minus the cube's center (x y z, mm) | sides (mm) | third side's angle from the vertical:")
    for label, error, sides, tilt, note in result["rows"]:
        if error is None:
            out.append(f"  {label:<58} {note}")
            continue
        text = f"  {label:<58} {_numbers(error):>18} | {_numbers(sides, '{:.0f}'):>9} |"
        text += f" {tilt:4.0f} deg" if tilt is not None else "      --"
        out.append(text + (f" | {note}" if note else ""))
    return out


def write_overlay(rgb: np.ndarray, mask: np.ndarray, cube_mask: np.ndarray, path: str) -> None:
    """The surroundings of mask and cube, enlarged: plain on the left; on the
    right the mask's points beside the cube in magenta and the cube's points
    the mask misses in cyan."""
    from PIL import Image

    either = mask | cube_mask
    rows, cols = np.where(either)
    if len(rows) == 0:
        rows, cols = np.array([0, rgb.shape[0] - 1]), np.array([0, rgb.shape[1] - 1])
    top, bottom = max(0, rows.min() - 12), min(rgb.shape[0], rows.max() + 13)
    left, right = max(0, cols.min() - 12), min(rgb.shape[1], cols.max() + 13)
    plain = np.array(rgb[top:bottom, left:right], dtype=np.uint8)
    marked = plain.copy()
    marked[(mask & ~cube_mask)[top:bottom, left:right]] = (255, 0, 255)
    marked[(cube_mask & ~mask)[top:bottom, left:right]] = (0, 255, 255)
    scale = max(1, min(8, 640 // max(plain.shape[:2])))
    both = np.concatenate([plain, np.full((plain.shape[0], 2, 3), 255, dtype=np.uint8), marked], axis=1)
    Image.fromarray(both).resize((both.shape[1] * scale, both.shape[0] * scale), Image.NEAREST).save(path)


def main(argv: list[str], box_of=open3d_box) -> int:
    if len(argv) != 2:
        print(__doc__.strip().split("Usage")[1].strip(" :\n"))
        return 2
    files = sorted(glob.glob(os.path.join(argv[1], RECORD_PATTERN)))
    if not files:
        print(f"no records ({RECORD_PATTERN}) in {argv[1]}")
        return 2
    for path in files:
        record = np.load(path)
        print(f"record {os.path.basename(path)}")
        for tag in (str(name) for name in record["names"]):
            result = analyse(record, tag, box_of)
            for line in lines_of(result):
                print(line)
            overlay = path[: -len(".npz")] + f"-{tag}.png"
            write_overlay(record["rgb"], result["mask"], result["cube_mask"], overlay)
            print(f"picture: {os.path.basename(overlay)}")
            print()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
