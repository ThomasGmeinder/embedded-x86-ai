"""How exactly does SAM 3's outline in the top picture give a cube's place? Step 1 of GAP_PLAN.md.

Run with .venv and PYTHONPATH = <workshop>/src, from the workshop folder:
    cube_places_from_sam3_outlines.py <result .json> <start layouts> <folder of a finished stack2-recording-rig run> [<tests>]

The place of a cube is estimated from one thing only: the outline that the
product's Sam3Outlines names for the cube in the top picture. The middle of
that outline is followed along the camera's line of sight (the scene's own
top-camera projection) down to the height at which the cube's centre is known
to be. No cube turn is estimated and nothing is fitted.

The estimate is compared with the cube's place in the scene's facts, in
millimetres on the table, in two parts:

1. The start of a test, for the environment seeds 0 to <start layouts> - 1:
   both cubes on the table, the arm at rest.
2. During tests: every test folder seed-* of the run (the first <tests> when
   given) is played again through the product's client from its environment
   seed and its stored commands, no model is run. At every EVERY-th step and
   at the last step the top picture is given to SAM 3. A test whose start
   layout the scene no longer draws for its seed is left out and counted.

What a cube is doing at a step is read from the scene's facts:
  "on the table"      the scene says the table carries it; height: table + half its size
  "on the blue cube"  the scene says the blue cube carries the red one; height: table +
                      the blue cube's size + half the red cube's size
  "held"              the scene says the gripper grasps it and neither of the above;
                      one camera cannot tell its height, so only found or not is counted
  "moving or elsewhere"  none of these; only found or not is counted

The table's height is in no fact. It is read from the facts at the start of a
test, where the scene puts every cube's centre half its size above the table;
both cubes must give the same height.

At every sample the function that follows the line of sight is checked on the
scene's own numbers: the cube's true centre, put into the picture and followed
back at its true height, must give the true place.

Refuses to overwrite its result file.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from so101_smolvla.sam3_outlines import Sam3Outlines
from so101_smolvla.sapien_config import OUTLINE_CODES
from so101_smolvla.sapien_env_client import SapienPolicyEnvironment

TASK = "stack2-recording-rig"
SOURCE, TARGET = "red", "blue"
CUBES = (SOURCE, TARGET)
EVERY = 25
LAYOUT_M = 1e-6
REPEATS_MM = 0.5
SAME_TABLE_M = 1e-4
LINE_OF_SIGHT_M = 1e-6
STATES = ("on the table", "on the blue cube", "held", "moving or elsewhere")


def in_picture(projection: np.ndarray, point: np.ndarray) -> tuple[np.ndarray, float]:
    """Column and line of a scene point (x, y, z) in the picture, and its depth."""
    seen = projection @ np.append(point, 1.0)
    return seen[:2] / seen[2], float(seen[2])


def place_at_height(projection: np.ndarray, column: float, line: float, height: float) -> np.ndarray:
    """The (x, y) of the point at this height that the camera shows at (column, line)."""
    rows = np.array([projection[0] - column * projection[2], projection[1] - line * projection[2]])
    return np.linalg.solve(rows[:, :2], -(rows[:, 2] * height + rows[:, 3]))


def table_height(facts: dict) -> float:
    heights = [facts["cube_positions"][cube][2] - facts["cube_sizes"][cube] / 2.0 for cube in CUBES]
    if abs(heights[0] - heights[1]) > SAME_TABLE_M:
        raise SystemExit(f"the two cubes give two table heights at the start: {heights}")
    return float(np.mean(heights))


def state_of(cube: str, facts: dict) -> str:
    if facts["table_supported"][cube]:
        return "on the table"
    if cube == SOURCE and facts["interfaces"][f"{SOURCE}_on_{TARGET}"]["supported"]:
        return "on the blue cube"
    if facts["grasped"][cube]:
        return "held"
    return "moving or elsewhere"


def centre_height(cube: str, state: str, facts: dict, table: float) -> float | None:
    sizes = facts["cube_sizes"]
    if state == "on the table":
        return table + sizes[cube] / 2.0
    if state == "on the blue cube":
        return table + sizes[TARGET] + sizes[cube] / 2.0
    return None


def sample(facts: dict, outlines, table: float) -> dict:
    """For both cubes: what the cube is doing, whether SAM 3 named it, and the estimate's error."""
    projection = np.asarray(facts["top_camera"]["projection"], dtype=np.float64)
    if projection.shape != (3, 4):
        raise SystemExit(f"the top camera's projection has shape {projection.shape}")
    cubes = {}
    for cube in CUBES:
        true = np.asarray(facts["cube_positions"][cube], dtype=np.float64)
        seen, depth = in_picture(projection, true)
        if depth > 0:
            back = place_at_height(projection, seen[0], seen[1], true[2])
            if np.abs(back - true[:2]).max() > LINE_OF_SIGHT_M:
                raise SystemExit(f"following the line of sight back gives {back} for {true}")
        state = state_of(cube, facts)
        mask = outlines.cubes == OUTLINE_CODES[cube]
        entry = {"state": state, "grasped": bool(facts["grasped"][cube]),
                 "named": bool(mask.any()), "outline_pixels": int(mask.sum())}
        height = centre_height(cube, state, facts, table)
        if entry["named"] and height is not None:
            lines, columns = np.nonzero(mask)
            column, line = float(columns.mean()), float(lines.mean())
            place = place_at_height(projection, column, line, height)
            error = 1000.0 * (place - true[:2])
            entry["error_mm"] = [round(float(error[0]), 3), round(float(error[1]), 3)]
            entry["distance_mm"] = round(float(np.hypot(*error)), 3)
            entry["mm_per_pixel"] = round(float(1000.0 * np.linalg.norm(
                place_at_height(projection, column + 1.0, line, height) - place)), 3)
            entry["from_the_robot_base_m"] = round(float(np.hypot(*true[:2])), 4)
        cubes[cube] = entry
    return cubes


def spread(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    array = np.asarray(values, dtype=np.float64)
    return {"median": round(float(np.median(array)), 2),
            "95th_percentile": round(float(np.percentile(array, 95)), 2),
            "largest": round(float(array.max()), 2)}


def summed(entries: list[dict]) -> dict:
    """Counts and error figures of one group of samples of one cube."""
    estimated = [entry for entry in entries if "distance_mm" in entry]
    figures: dict = {"samples": len(entries), "named_by_sam3": sum(1 for entry in entries if entry["named"]),
                     "with_an_estimate": len(estimated)}
    if estimated:
        errors = np.array([entry["error_mm"] for entry in estimated])
        figures["distance_mm"] = spread([entry["distance_mm"] for entry in estimated])
        figures["mean_error_x_y_mm"] = [round(float(value), 2) for value in errors.mean(axis=0)]
        figures["mm_per_pixel"] = spread([entry["mm_per_pixel"] for entry in estimated])
    return figures


def main(result_name: str, start_layouts: str, run_folder: str, tests: str | None = None) -> None:
    result_file, run = Path(result_name), Path(run_folder)
    if result_file.exists():
        raise SystemExit(f"{result_file} exists; choose another name")
    seeds = list(range(int(start_layouts)))
    folders = sorted(run.glob("seed-*"))
    if tests is not None:
        folders = folders[: int(tests)]
    if not folders:
        raise SystemExit(f"{run} holds no test folder seed-*")
    stored_results = {folder: json.loads((folder / "result.json").read_text()) for folder in folders}
    for folder, stored in stored_results.items():
        if stored["task_mode"] != TASK:
            raise SystemExit(f"{folder} is a test of {stored['task_mode']}, not of {TASK}")
    horizon = max(int(stored["steps_per_command"]) for stored in stored_results.values())

    start_rows, test_rows, tests_done, left_out = [], [], [], []
    env = SapienPolicyEnvironment(horizon=horizon, task_mode=TASK)
    try:
        sam3 = Sam3Outlines()
        try:
            for seed in seeds:
                observation = env.reset(seed)
                facts = env.facts
                sam3.start_layout()
                _, found = sam3.outline(observation)
                cubes = sample(facts, found["top"], table_height(facts))
                start_rows.append({"environment_seed": seed, "cubes": cubes})
                print(f"start, seed {seed}: " + ", ".join(
                    f"{cube} {cubes[cube].get('distance_mm', 'no estimate')} mm" for cube in CUBES),
                    flush=True)

            for folder in folders:
                stored = stored_results[folder]
                path = np.load(folder / "trajectory.npz")
                commands = path["commanded"]
                began = time.monotonic()
                observation = env.reset(int(stored["environment_seed"]))
                facts = env.facts
                layout_differs = max(
                    float(np.abs(np.asarray(facts["initial_layout"][cube])
                                 - np.asarray(stored["initial_layout"][cube])).max())
                    for cube in CUBES)
                if layout_differs > LAYOUT_M:
                    left_out.append({"test": folder.name, "start_layout_differs_by_m": layout_differs})
                    print(f"{folder.name}: left out, the scene's start layout differs from the stored "
                          f"one by {layout_differs:.4f} m", flush=True)
                    continue
                table = table_height(facts)
                env.set_command(SOURCE, TARGET)
                sam3.start_layout()
                replay_differs_mm, samples = 0.0, 0
                for step, command in enumerate(commands):
                    moved = env.step(command)
                    facts = moved.facts
                    for cube in CUBES:
                        replay_differs_mm = max(replay_differs_mm, float(1000.0 * np.abs(
                            np.asarray(facts["cube_positions"][cube])
                            - path[f"cube_position_{cube}"][step]).max()))
                    last = step + 1 == len(commands)
                    if (step + 1) % EVERY == 0 or last:
                        _, found = sam3.outline(moved.observation)
                        test_rows.append({"test": folder.name, "step": step + 1, "last_step": last,
                                          "stacked": bool(facts["success"]),
                                          "cubes": sample(facts, found["top"], table)})
                        samples += 1
                tests_done.append({
                    "test": folder.name, "steps": int(len(commands)), "samples": samples,
                    "stored_test_stacked": bool(stored["success"]),
                    "stacked_at_the_last_step": bool(facts["success"]),
                    "replay_differs_from_the_stored_test_by_mm": round(replay_differs_mm, 3),
                    "replay_repeats_the_stored_test": replay_differs_mm <= REPEATS_MM,
                    "seconds": round(time.monotonic() - began, 1)})
                print(f"{folder.name}: {json.dumps(tests_done[-1])}", flush=True)
        finally:
            sam3.close()
    finally:
        env.close()

    during = {
        f"{cube} cube, {state}": summed(
            [row["cubes"][cube] for row in test_rows if row["cubes"][cube]["state"] == state])
        for cube in CUBES for state in STATES}
    summary = {
        "start of a test": {
            f"{cube} cube": summed([row["cubes"][cube] for row in start_rows]) for cube in CUBES},
        "during tests": {name: figures for name, figures in during.items() if figures["samples"]},
        "during tests, blue cube on the table while the red cube is held": summed(
            [row["cubes"][TARGET] for row in test_rows
             if row["cubes"][TARGET]["state"] == "on the table"
             and row["cubes"][SOURCE]["state"] == "held"]),
        "last step of the tests that end stacked, red cube": summed(
            [row["cubes"][SOURCE] for row in test_rows if row["last_step"] and row["stacked"]]),
    }
    result = {
        "task": TASK,
        "start_environment_seeds": seeds,
        "run": str(run),
        "sampled_every_steps": EVERY,
        "tests_played_again": len(tests_done),
        "tests_that_repeat_the_stored_test": sum(
            1 for test in tests_done if test["replay_repeats_the_stored_test"]),
        "tests_left_out": left_out,
        "sam3": sam3.provenance,
        "summary": summary,
        "tests": tests_done,
        "start_rows": start_rows,
        "test_rows": test_rows,
    }
    result_file.parent.mkdir(parents=True, exist_ok=True)
    result_file.write_text(json.dumps(result, indent=1, default=str) + "\n", encoding="utf-8")
    print(json.dumps({key: result[key] for key in (
        "tests_played_again", "tests_that_repeat_the_stored_test", "tests_left_out", "summary")},
        indent=1), flush=True)
    print(f"wrote {result_file}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
