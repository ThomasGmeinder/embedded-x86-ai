"""Does SAM 3 outline and name the two cubes of the stacking scene? Step 0 of GAP_PLAN.md.

Run with .venv and PYTHONPATH = <workshop>/src, from the workshop folder:
    sam3_on_the_stacking_scene.py <result .json> [<layouts>]

For each of the environment seeds 0 to <layouts> - 1 (20 when not given) the
stacking scene is started through the product's client (SapienPolicyEnvironment),
as a test starts it; the layout is the one the scene draws for that seed today
(the stored runs of 2026-11-20 hold other layouts for some seeds and are not
used). The two pictures of the start (top and wrist camera, the arm at rest) are
given to SAM 3 through the product's Sam3Outlines, which asks for the word "cube"
and names every outline by the colour inside it.

The scene has no cube maps of its own for this task. What an outline is checked
against is the cube's centre from the scene's facts, put into the picture with the
scene's own camera projection. That projection is itself checked: the picture must
show the cube's colour at the projected centre (it is read with the product's
cube_colours).

Per camera and cube the result says: whether the cube's centre is in the picture,
whether an outline was named for the cube, whether that outline holds the centre,
how far the outline's middle is from it in pixels, and the outline's size against
the size of the cube's eight corners' hull in the picture (corners of a cube that
stands square to the table's axes; the scene's facts do not hold how a cube is
turned, so this ratio is rough). Also: outlines with no cube's name, and SAM 3's
seconds per picture.

Only the start of a test is looked at: no cube in the gripper, no finished stack.
Refuses to overwrite its result file. A sheet of the first SHEET_TESTS top pictures
with the named outlines drawn is written beside it.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from so101_smolvla.sam3_outlines import CAMERAS, Sam3Outlines, cube_colours
from so101_smolvla.sapien_config import OUTLINE_CODES
from so101_smolvla.sapien_env_client import SapienPolicyEnvironment

TASK = "stack2-recording-rig"
CUBES = ("red", "blue")
SHEET_TESTS = 6
PAINT = {"red": (255, 255, 0), "blue": (255, 0, 255)}


def in_picture(projection: np.ndarray, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Columns and rows of ``points`` (rows of x, y, z in the scene), and their depth."""
    rows = (projection @ np.column_stack([points, np.ones(len(points))]).T).T
    return rows[:, :2] / rows[:, 2:3], rows[:, 2]


def corners(centre: np.ndarray, size: float) -> np.ndarray:
    half = size / 2.0
    return np.array([centre + half * np.array([a, b, c])
                     for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)])


def spread(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    array = np.asarray(values, dtype=np.float64)
    return {"smallest": round(float(array.min()), 3), "median": round(float(np.median(array)), 3),
            "largest": round(float(array.max()), 3)}


def main(result_name: str, layouts: str = "20") -> None:
    result_file = Path(result_name)
    sheet_file = result_file.with_suffix(".png")
    for file in (result_file, sheet_file):
        if file.exists():
            raise SystemExit(f"{file} exists; choose another name")
    seeds = list(range(int(layouts)))
    if not seeds:
        raise SystemExit("no layout asked for")

    rows, sheet = [], []
    env = SapienPolicyEnvironment(task_mode=TASK)
    try:
        sam3 = Sam3Outlines()
        try:
            print("SAM 3:", json.dumps(sam3.provenance, default=str)[:400], flush=True)
            for seed in seeds:
                observation = env.reset(seed)
                facts = env.facts
                sam3.start_layout()
                began = time.perf_counter()
                _, found = sam3.outline(observation)
                asked_seconds = time.perf_counter() - began
                row = {"environment_seed": seed, "layout": facts["initial_layout"],
                       "seconds_for_both_pictures": round(asked_seconds, 3), "cameras": {}}
                for camera in CAMERAS:
                    picture = getattr(observation, camera)
                    outlines = found[camera]
                    projection = np.asarray(facts[f"{camera}_camera"]["projection"], dtype=np.float64)
                    if projection.shape != (3, 4):
                        raise SystemExit(f"the {camera} camera's projection has shape {projection.shape}")
                    cubes = {}
                    for cube in CUBES:
                        centre = np.asarray(facts["cube_positions"][cube], dtype=np.float64)
                        (place,), (depth,) = in_picture(projection, centre[None, :])
                        column, line = int(round(place[0])), int(round(place[1]))
                        seen = bool(depth > 0 and 0 <= column < picture.shape[1]
                                    and 0 <= line < picture.shape[0])
                        entry = {"centre_in_the_picture": seen}
                        mask = outlines.cubes == OUTLINE_CODES[cube]
                        entry["outline_named"] = bool(mask.any())
                        entry["outline_pixels"] = int(mask.sum())
                        if seen:
                            entry["centre_px"] = [column, line]
                            entry["picture_shows_the_cubes_colour_at_the_centre"] = bool(
                                cube_colours(picture[line, column][None, :])[cube][0])
                            hull_points, hull_depth = in_picture(
                                projection, corners(centre, float(facts["cube_sizes"][cube])))
                            if (hull_depth > 0).all():
                                hull = cv2.convexHull(hull_points.astype(np.float32))
                                entry["hull_pixels"] = round(float(cv2.contourArea(hull)), 1)
                            if entry["outline_named"]:
                                entry["outline_holds_the_centre"] = bool(mask[line, column])
                                lines, columns = np.nonzero(mask)
                                entry["outline_middle_from_the_centre_px"] = round(float(np.hypot(
                                    columns.mean() - place[0], lines.mean() - place[1])), 2)
                        cubes[cube] = entry
                    row["cameras"][camera] = {
                        "sam3_seconds": round(outlines.seconds, 3),
                        "outlines": len(outlines.found),
                        "outlines_with_no_cubes_name": sum(1 for one in outlines.found if one.cube is None),
                        "named": [one.cube for one in outlines.found],
                        "cubes": cubes,
                    }
                rows.append(row)
                top = row["cameras"]["top"]
                print(f"seed {seed}: top {top['named']} in {top['sam3_seconds']} s, wrist "
                      f"{row['cameras']['wrist']['named']} in {row['cameras']['wrist']['sam3_seconds']} s; "
                      "top holds the centre: "
                      f"{ {cube: top['cubes'][cube].get('outline_holds_the_centre') for cube in CUBES} }",
                      flush=True)
                if len(sheet) < SHEET_TESTS:
                    drawn = observation.top.copy()
                    for cube in CUBES:
                        edges, _ = cv2.findContours(
                            (found["top"].cubes == OUTLINE_CODES[cube]).astype(np.uint8),
                            cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                        cv2.drawContours(drawn, edges, -1, PAINT[cube], 1)
                        if "centre_px" in top["cubes"][cube]:
                            cv2.drawMarker(drawn, tuple(top["cubes"][cube]["centre_px"]), (255, 255, 255),
                                           cv2.MARKER_CROSS, 7, 1)
                    sheet.append(drawn)
        finally:
            sam3.close()
    finally:
        env.close()

    summary = {}
    for camera in CAMERAS:
        for cube in CUBES:
            entries = [row["cameras"][camera]["cubes"][cube] for row in rows]
            seen = [entry for entry in entries if entry["centre_in_the_picture"]]
            named = [entry for entry in seen if entry["outline_named"]]
            summary[f"{camera} camera, {cube} cube"] = {
                "tests": len(entries),
                "centre_in_the_picture": len(seen),
                "of_those_the_picture_shows_the_cubes_colour_at_the_centre": sum(
                    1 for entry in seen if entry["picture_shows_the_cubes_colour_at_the_centre"]),
                "of_those_an_outline_was_named_for_the_cube": len(named),
                "of_those_the_outline_holds_the_centre": sum(
                    1 for entry in named if entry["outline_holds_the_centre"]),
                "outline_named_although_the_centre_is_not_in_the_picture": sum(
                    1 for entry in entries if entry["outline_named"] and not entry["centre_in_the_picture"]),
                "outline_middle_from_the_centre_px": spread(
                    [entry["outline_middle_from_the_centre_px"] for entry in named]),
                "outline_pixels_over_hull_pixels": spread(
                    [entry["outline_pixels"] / entry["hull_pixels"] for entry in named
                     if entry.get("hull_pixels")]),
            }
    result = {
        "task": TASK,
        "environment_seeds": seeds,
        "tests": len(rows),
        "sam3": sam3.provenance,
        "summary": summary,
        "outlines_with_no_cubes_name": {
            camera: sum(row["cameras"][camera]["outlines_with_no_cubes_name"] for row in rows)
            for camera in CAMERAS},
        "sam3_seconds_per_picture": {
            camera: spread([row["cameras"][camera]["sam3_seconds"] for row in rows])
            for camera in CAMERAS},
        "rows": rows,
    }
    result_file.parent.mkdir(parents=True, exist_ok=True)
    result_file.write_text(json.dumps(result, indent=1, default=str) + "\n", encoding="utf-8")
    cv2.imwrite(str(sheet_file), cv2.cvtColor(np.hstack(sheet), cv2.COLOR_RGB2BGR))
    print(json.dumps({key: result[key] for key in (
        "tests", "summary", "outlines_with_no_cubes_name", "sam3_seconds_per_picture")}, indent=1),
        flush=True)
    print(f"wrote {result_file} and {sheet_file}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
