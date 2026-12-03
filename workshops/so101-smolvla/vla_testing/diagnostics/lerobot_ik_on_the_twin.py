"""Does LeRobot's own inverse kinematics qualify for moving the twin's gripper? Step 0 of GAP_PLAN.md.

Run from the workshop folder with a Python environment that holds lerobot 0.7.0 and
its extra "placo-dep" (placo>=0.9.6,<0.9.16) and scipy; neither project environment
has placo:
    lerobot_ik_on_the_twin.py <output folder of arm_poses_from_the_scene.py> <result .json> [<places per side>]

The solver is LeRobot's RobotKinematics (lerobot/model/kinematics.py), loaded with
the robot model the scene uses (the URDF named in arm-poses.json), the frame
gripper_frame_link that LeRobot aims at by default, and the five arm joints.

1. Forward. For every stored step of the replayed test: where LeRobot has
   gripper_frame_link for the simulator's joint angles, against where the scene
   has it. More than FORWARD_MM apart ends the script: the rest would not be about
   the twin.

2. Inverse. Targets: the gripper pointing straight down, gripper_frame_link at
   <places per side> x <places per side> places over the reachable square, at
   three heights (the red cube's centre when it stands on the table, when it
   stands on the blue cube, and CARRY_ABOVE_PLACE_M above that), with the line
   between the two fingertips in each of JAW_DIRECTIONS_DEG. The jaws are the
   same turned by half a turn, so a target counts as reached when either of the
   two opposite directions is. Kinematics only: nothing checks that the arm,
   the table and the cubes do not touch.
   Asked from the arm's pose at the first stored step, in three ways:
     one call          LeRobot's default of 8 solver steps
     one call, many    MANY_STEPS solver steps (the function's max_iters)
     along a line      targets STEP_M apart on a straight line from the start,
                       every call starting from the answer before it, then
                       SETTLE_CALLS more calls at the target; this is how
                       LeRobot's own processor steps use the solver
   each with LeRobot's default orientation weight 0.01 and with 1.0.
   Read from every answer with LeRobot's forward kinematics: how far the frame
   is from the target, how far the gripper tilts from straight down, how far
   the fingertip line is turned from the asked direction, and whether the
   joints are inside the simulator's limits. "Reached": within TIP_MM,
   TILT_DEG and JAW_DEG and inside the limits.

3. For every target that no way reached: a search (scipy least_squares inside
   the joint limits, through the same forward kinematics) from the start pose
   and up to SEARCH_STARTS - 1 random poses says whether any pose reaches it.
   None found is not a proof that none exists.

4. Poses the arm can take by construction. Joint angles are drawn evenly inside
   the limits; a setting is kept when LeRobot's forward kinematics puts the
   frame over the reachable square, between the lowest and the highest of the
   three heights, with the gripper at most SAMPLED_TILT_DEG from straight down.
   The pose of each of the SAMPLED_POSES kept settings is asked in the same
   three ways from the same start pose. "Reached": the frame within TIP_MM and
   the whole orientation within TILT_DEG of the pose, inside the limits. This
   grades the solver alone, since every target has a pose. Each pose is also
   asked with the gripper turned half a turn about its approach axis (the jaws
   swapped, the same grasp); whether that one has a pose is not known.

"Inside the limits" allows LIMIT_DEG, because the simulator gives its limits in
single precision. For the answers that are not reached, the result counts per
joint how many hold it within ON_A_LIMIT_DEG of a limit.

Refuses to overwrite its result file.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp

from lerobot.model.kinematics import RobotKinematics

FRAME = "gripper_frame_link"
HAND = "gripper_link"
FORWARD_MM = 0.5
STEP_M = 0.005
SETTLE_CALLS = 5
MANY_STEPS = 200
WEIGHTS = (0.01, 1.0)
JAW_DIRECTIONS_DEG = tuple(range(0, 360, 45))
CARRY_ABOVE_PLACE_M = 0.07
TIP_MM, TILT_DEG, JAW_DEG = 2.0, 3.0, 5.0
SEARCH_STARTS = 30
SAMPLED_POSES = 500
SAMPLED_TILT_DEG = 60.0
SAMPLED_TRIES = 5_000_000
ROLL_PROBE_DEG = 20.0
# The simulator hands its joint limits out in single precision, so an answer that the solver
# holds exactly on a limit differs from the simulator's number by up to about 0.00002 degrees.
LIMIT_DEG = 1e-3
ON_A_LIMIT_DEG = 0.01
DOWN = np.array([0.0, 0.0, -1.0])


def angle_deg(one: np.ndarray, other: np.ndarray) -> float:
    cosine = one @ other / (np.linalg.norm(one) * np.linalg.norm(other))
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def turn_deg(one: np.ndarray, other: np.ndarray) -> float:
    """The angle of the one turn that takes one orientation to the other."""
    trace = np.trace(one[:3, :3].T @ other[:3, :3])
    return float(np.degrees(np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0))))


def spread(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "median": round(float(np.median(array)), 3),
        "95th_percentile": round(float(np.percentile(array, 95)), 3),
        "largest": round(float(array.max()), 3),
    }


def main(poses_folder: str, result_name: str, per_side: str = "5") -> None:
    folder, result_file, side = Path(poses_folder), Path(result_name), int(per_side)
    if result_file.exists():
        raise SystemExit(f"{result_file} exists; choose another name")
    facts = json.loads((folder / "arm-poses.json").read_text())
    stored = np.load(folder / "arm-poses.npz")
    arm = list(facts["arm_joints"])
    limits = np.degrees(np.asarray(facts["joint_limits_rad"], dtype=np.float64)[: len(arm)])
    low, high = limits[:, 0], limits[:, 1]
    frame = RobotKinematics(facts["urdf"], FRAME, arm)
    hand = RobotKinematics(facts["urdf"], HAND, arm)

    def forward(joints_deg: np.ndarray) -> np.ndarray:
        return np.array(frame.forward_kinematics(np.asarray(joints_deg, dtype=np.float64)),
                        dtype=np.float64)

    # 1. Forward kinematics against the scene.
    joints_deg = np.degrees(stored["joints_rad"][:, : len(arm)])
    apart_mm, turned_deg = [], []
    for angles, scene in zip(joints_deg, stored[FRAME]):
        pose = forward(angles)
        apart_mm.append(1000.0 * float(np.linalg.norm(pose[:3, 3] - scene[:3, 3])))
        turned_deg.append(turn_deg(pose, scene))
    forward_check = {
        "steps": int(len(joints_deg)),
        "largest_place_difference_mm": round(max(apart_mm), 4),
        "largest_turn_difference_deg": round(max(turned_deg), 4),
    }
    print("forward kinematics against the scene:", json.dumps(forward_check), flush=True)
    if max(apart_mm) > FORWARD_MM:
        raise SystemExit(f"LeRobot's {FRAME} is up to {max(apart_mm):.3f} mm from the scene's; "
                         "its inverse kinematics would not be about the twin")

    # The gripper's own directions in the frame, read and not assumed: the axis the
    # wrist roll turns about, pointing out of the hand, and the line between the fingertips.
    start = joints_deg[0].copy()
    start_pose = forward(start)
    rolled = start.copy()
    rolled[arm.index("wrist_roll")] += ROLL_PROBE_DEG
    by_roll = Rotation.from_matrix(start_pose[:3, :3].T @ forward(rolled)[:3, :3]).as_rotvec()
    approach = by_roll / np.linalg.norm(by_roll)
    hand_place = np.array(hand.forward_kinematics(start), dtype=np.float64)[:3, 3]
    if (start_pose[:3, :3] @ approach) @ (start_pose[:3, 3] - hand_place) < 0:
        approach = -approach
    between = np.einsum("nji,nj->ni", stored[FRAME][:, :3, :3],
                        stored["finger2_tip"][:, :3, 3] - stored["finger1_tip"][:, :3, 3])
    across = between - np.outer(between @ approach, approach)
    jaw = across[np.argmax(np.linalg.norm(across, axis=1))]
    jaw = jaw / np.linalg.norm(jaw)
    # One fixed direction is taken for the fingertip line, read where the jaw is widest. How far
    # the steps with the jaw at least half as wide differ from it (a nearly closed jaw leaves only
    # the fingertips' sideways offset, which says nothing about the direction it opens in).
    widths = np.linalg.norm(across, axis=1)
    jaw_varies_deg = max(angle_deg(row, jaw) for row, width in zip(across, widths)
                         if width >= widths.max() / 2.0)
    print(f"approach axis in the frame {np.round(approach, 4).tolist()}, fingertip line "
          f"{np.round(jaw, 4).tolist()} (within {jaw_varies_deg:.2f} deg over the stored steps "
          "with the jaw at least half open)", flush=True)
    in_frame = np.column_stack([approach, jaw, np.cross(approach, jaw)])

    def straight_down(direction_deg: float) -> np.ndarray:
        line = np.array([np.cos(np.radians(direction_deg)), np.sin(np.radians(direction_deg)), 0.0])
        return np.column_stack([DOWN, line, np.cross(DOWN, line)]) @ in_frame.T

    def inside(angles: np.ndarray) -> bool:
        return bool(np.all(angles >= low - LIMIT_DEG) and np.all(angles <= high + LIMIT_DEG))

    def on_a_limit(answers: list[np.ndarray]) -> dict[str, int]:
        """For each arm joint, how many of these answers hold it on one of its limits."""
        return {name: sum(1 for angles in answers
                          if min(abs(angles[index] - low[index]), abs(angles[index] - high[index]))
                          <= ON_A_LIMIT_DEG)
                for index, name in enumerate(arm)}

    def measure(angles: np.ndarray, target: np.ndarray) -> dict:
        pose = forward(angles)
        line = pose[:3, :3] @ jaw
        line[2] = 0.0
        asked = target[:3, :3] @ jaw
        answer = {
            "angles": angles,
            "tip_mm": 1000.0 * float(np.linalg.norm(pose[:3, 3] - target[:3, 3])),
            "tilt_deg": angle_deg(pose[:3, :3] @ approach, DOWN),
            "jaw_deg": angle_deg(line, asked) if np.linalg.norm(line) > 1e-9 else 180.0,
            "inside_limits": inside(angles),
        }
        answer["place_reached"] = answer["tip_mm"] <= TIP_MM and answer["inside_limits"]
        answer["reached"] = (answer["place_reached"] and answer["tilt_deg"] <= TILT_DEG
                             and answer["jaw_deg"] <= JAW_DEG)
        return answer

    def solve(current: np.ndarray, target: np.ndarray, weight: float, steps: int = 8) -> np.ndarray:
        """One inverse call the way LeRobot's own processor steps make it.

        inverse_kinematics writes the joints it starts from into the model but takes its first
        solver step with the link places the model had before (kinematics.py:126-138). LeRobot's
        processors compute the forward kinematics of the measured joints in the same control
        step before they ask (so_follower/robot_kinematic_processor.py:105-106, :342-344), so
        there the model is always at the joints the call starts from. Without this the same
        request gives different answers (measured 2026-12-03: up to 291 degrees apart).
        """
        frame.forward_kinematics(current)
        return frame.inverse_kinematics(current, target, 1.0, weight, max_iters=steps)

    def one_call(target: np.ndarray, weight: float, steps: int) -> tuple[np.ndarray, int]:
        return solve(start, target, weight, steps), 1

    def along_a_line(target: np.ndarray, weight: float) -> tuple[np.ndarray, int]:
        far = float(np.linalg.norm(target[:3, 3] - start_pose[:3, 3]))
        pieces = max(1, int(np.ceil(far / STEP_M)))
        turns = Slerp([0.0, 1.0], Rotation.from_matrix([start_pose[:3, :3], target[:3, :3]]))
        angles = start
        for piece in range(1, pieces + 1):
            share = piece / pieces
            waypoint = np.eye(4)
            waypoint[:3, 3] = start_pose[:3, 3] + share * (target[:3, 3] - start_pose[:3, 3])
            waypoint[:3, :3] = turns(share).as_matrix()
            angles = solve(angles, waypoint, weight)
        for _ in range(SETTLE_CALLS):
            angles = solve(angles, target, weight)
        return angles, pieces + SETTLE_CALLS

    ways = {
        "one call (8 solver steps)": lambda target, weight: one_call(target, weight, 8),
        f"one call, {MANY_STEPS} solver steps": lambda target, weight: one_call(target, weight, MANY_STEPS),
        f"along a line, {1000 * STEP_M:.0f} mm apart": along_a_line,
    }

    # 2. The targets.
    table = float(facts["table_height_m"])
    sizes = facts["cube_sizes_m"]
    on_table = table + sizes["red"] / 2.0
    on_cube = table + sizes["blue"] + sizes["red"] / 2.0
    heights = {
        "red cube on the table": on_table,
        "red cube on the blue cube": on_cube,
        "carried above the blue cube": on_cube + CARRY_ABOVE_PLACE_M,
    }
    centre = np.asarray(facts["reachable_square_m"]["centre"], dtype=np.float64)
    half = np.asarray(facts["reachable_square_m"]["half_extent"], dtype=np.float64)
    xs = np.linspace(centre[0] - half[0], centre[0] + half[0], side)
    ys = np.linspace(centre[1] - half[1], centre[1] + half[1], side)
    targets = []
    for height_name, z in heights.items():
        for ix, x in enumerate(xs):
            for iy, y in enumerate(ys):
                for direction in JAW_DIRECTIONS_DEG:
                    pose = np.eye(4)
                    pose[:3, 3] = (x, y, z)
                    pose[:3, :3] = straight_down(direction)
                    targets.append({"height": height_name, "ix": ix, "iy": iy,
                                    "direction": direction, "pose": pose})
    pairs = sorted({(t["height"], t["ix"], t["iy"], t["direction"] % 180) for t in targets})
    print(f"{len(targets)} poses asked, {len(pairs)} targets (opposite jaw directions are one "
          f"target), from the start pose {np.round(start, 1).tolist()} deg", flush=True)

    summary, reached_by_any = {}, set()
    for way_name, way in ways.items():
        for weight in WEIGHTS:
            label = f"{way_name}, orientation weight {weight}"
            answers, per_call_ms = {}, []
            for target in targets:
                began = time.perf_counter()
                angles, calls = way(target["pose"], weight)
                per_call_ms.append(1000.0 * (time.perf_counter() - began) / calls)
                answers[(target["height"], target["ix"], target["iy"], target["direction"])] = (
                    measure(np.asarray(angles, dtype=np.float64)[: len(arm)], target["pose"]))
            reached = {pair for pair in pairs if any(
                answers[(pair[0], pair[1], pair[2], pair[3] + half_turn)]["reached"]
                for half_turn in (0, 180))}
            place = {pair for pair in pairs if any(
                answers[(pair[0], pair[1], pair[2], pair[3] + half_turn)]["place_reached"]
                for half_turn in (0, 180))}
            reached_by_any |= reached
            grids = {}
            for height_name in heights:
                grid = np.zeros((side, side), dtype=int)
                for _, ix, iy, _ in (pair for pair in reached if pair[0] == height_name):
                    grid[ix, iy] += 1
                grids[height_name] = grid.tolist()
            summary[label] = {
                "targets_reached": len(reached),
                "targets": len(pairs),
                "reached_by_height": {name: sum(1 for pair in reached if pair[0] == name)
                                      for name in heights},
                "targets_with_the_place_reached_whatever_the_orientation": len(place),
                "answers_outside_the_joint_limits": sum(
                    1 for answer in answers.values() if not answer["inside_limits"]),
                "answers_not_reached": sum(1 for answer in answers.values() if not answer["reached"]),
                "of_those_with_the_joint_on_a_limit": on_a_limit(
                    [answer["angles"] for answer in answers.values() if not answer["reached"]]),
                "tip_mm": spread([answer["tip_mm"] for answer in answers.values()]),
                "tilt_deg": spread([answer["tilt_deg"] for answer in answers.values()]),
                "jaw_deg": spread([answer["jaw_deg"] for answer in answers.values()]),
                "ms_per_call": spread(per_call_ms),
                "jaw_directions_reached_per_place_of_4": grids,
            }
            print(f"{label}: {len(reached)} of {len(pairs)} targets reached "
                  f"({summary[label]['reached_by_height']}), tip median "
                  f"{summary[label]['tip_mm']['median']} mm, {summary[label]['ms_per_call']['median']} "
                  "ms a call", flush=True)

    # 4. Poses the arm can take by construction: LeRobot's forward kinematics of drawn joint angles.
    drawn = np.random.default_rng(1)
    sampled, tries = [], 0
    while len(sampled) < SAMPLED_POSES:
        tries += 1
        if tries > SAMPLED_TRIES:
            raise SystemExit(f"{SAMPLED_TRIES} joint settings drawn, only {len(sampled)} of "
                             f"{SAMPLED_POSES} lie over the reachable square")
        pose = forward(drawn.uniform(low, high))
        tilt = angle_deg(pose[:3, :3] @ approach, DOWN)
        if (abs(pose[0, 3] - centre[0]) <= half[0] and abs(pose[1, 3] - centre[1]) <= half[1]
                and on_table <= pose[2, 3] <= on_cube + CARRY_ABOVE_PLACE_M
                and tilt <= SAMPLED_TILT_DEG):
            sampled.append((pose, tilt))
    print(f"{SAMPLED_POSES} poses kept of {tries} joint settings drawn", flush=True)
    bands = [(lower, lower + 20) for lower in range(0, int(SAMPLED_TILT_DEG), 20)]
    # The two jaws are alike: the gripper turned half a turn about its approach axis is the same grasp.
    jaws_swapped = Rotation.from_rotvec(np.pi * approach).as_matrix()
    sampled_summary = {}
    for way_name, way in ways.items():
        for weight in WEIGHTS:
            label = f"{way_name}, orientation weight {weight}"
            rows, missed = [], []
            for pose, tilt in sampled:
                other = pose.copy()
                other[:3, :3] = pose[:3, :3] @ jaws_swapped
                reached = []
                for asked in (pose, other):
                    angles, _ = way(asked, weight)
                    angles = np.asarray(angles, dtype=np.float64)[: len(arm)]
                    got = forward(angles)
                    tip = 1000.0 * float(np.linalg.norm(got[:3, 3] - asked[:3, 3]))
                    turned = turn_deg(got, asked)
                    reached.append(tip <= TIP_MM and turned <= TILT_DEG and inside(angles))
                    if asked is pose:
                        as_drawn = (tip, turned, tip <= TIP_MM and inside(angles))
                        if not reached[0]:
                            missed.append(angles)
                rows.append((tilt, *as_drawn, reached[0], reached[0] or reached[1]))
            sampled_summary[label] = {
                "poses": len(rows),
                "reached_as_drawn": sum(1 for row in rows if row[4]),
                "reached_as_drawn_or_with_the_jaws_swapped": sum(1 for row in rows if row[5]),
                "place_reached_whatever_the_orientation": sum(1 for row in rows if row[3]),
                "reached_either_way_by_tilt_from_straight_down_deg": {
                    f"{lower} to {upper}": [sum(1 for row in rows if lower <= row[0] < upper and row[5]),
                                            sum(1 for row in rows if lower <= row[0] < upper)]
                    for lower, upper in bands},
                "as_drawn_tip_mm": spread([row[1] for row in rows]),
                "as_drawn_turn_deg": spread([row[2] for row in rows]),
                "not_reached_as_drawn": len(missed),
                "of_those_with_the_joint_on_a_limit": on_a_limit(missed),
            }
            print(f"poses the arm can take, {label}: {sampled_summary[label]['reached_as_drawn']} of "
                  f"{len(rows)} reached as drawn, "
                  f"{sampled_summary[label]['reached_as_drawn_or_with_the_jaws_swapped']} as drawn or "
                  "with the jaws swapped, by tilt "
                  f"{sampled_summary[label]['reached_either_way_by_tilt_from_straight_down_deg']}; "
                  f"of the {len(missed)} missed as drawn, joint on a limit "
                  f"{sampled_summary[label]['of_those_with_the_joint_on_a_limit']}", flush=True)

    # 3. Is there a pose at all for what no way reached?
    by_key = {(t["height"], t["ix"], t["iy"], t["direction"]): t["pose"] for t in targets}
    random = np.random.default_rng(0)
    starts = [start] + [random.uniform(low, high) for _ in range(SEARCH_STARTS - 1)]

    def searched(target: np.ndarray) -> bool:
        def miss(angles: np.ndarray) -> np.ndarray:
            pose = forward(angles)
            turned = Rotation.from_matrix(target[:3, :3].T @ pose[:3, :3]).as_rotvec()
            return np.concatenate([1000.0 * (pose[:3, 3] - target[:3, 3]), np.degrees(turned)])
        for begin in starts:
            found = least_squares(miss, np.clip(begin, low, high), bounds=(low, high))
            if measure(found.x, target)["reached"]:
                return True
        return False

    left = [pair for pair in pairs if pair not in reached_by_any]
    began = time.perf_counter()
    has_a_pose = []
    for number, pair in enumerate(left, 1):
        if any(searched(by_key[(pair[0], pair[1], pair[2], pair[3] + half_turn)])
               for half_turn in (0, 180)):
            has_a_pose.append(pair)
        if number % 10 == 0 or number == len(left):
            print(f"search: {number} of {len(left)} targets, a pose found for {len(has_a_pose)}, "
                  f"{time.perf_counter() - began:.0f} s", flush=True)
    search = {
        "targets_no_way_reached": len(left),
        "of_those_a_search_found_a_pose_for": len(has_a_pose),
        "found_by_height": {name: sum(1 for pair in has_a_pose if pair[0] == name) for name in heights},
        "none_found_by_height": {
            name: sum(1 for pair in left if pair[0] == name and pair not in has_a_pose)
            for name in heights},
        "starts_per_pose": SEARCH_STARTS,
        "seconds": round(time.perf_counter() - began, 1),
    }
    print("search for what no way reached:", json.dumps(search), flush=True)

    result = {
        "poses": str(folder),
        "urdf": facts["urdf"],
        "frame": FRAME,
        "forward_against_the_scene": forward_check,
        "approach_axis_in_the_frame": np.round(approach, 4).tolist(),
        "fingertip_line_in_the_frame": np.round(jaw, 4).tolist(),
        "fingertip_line_varies_over_the_stored_steps_deg": round(jaw_varies_deg, 3),
        "start_pose_deg": np.round(start, 3).tolist(),
        "joint_limits_deg": np.round(limits, 2).tolist(),
        "heights_m": heights,
        "places_x_m": np.round(xs, 4).tolist(),
        "places_y_m": np.round(ys, 4).tolist(),
        "jaw_directions_deg": list(JAW_DIRECTIONS_DEG),
        "reached_means": {"tip_mm": TIP_MM, "tilt_deg": TILT_DEG, "jaw_deg": JAW_DEG,
                          "inside_the_joint_limits": True},
        "ways": summary,
        "search": search,
        "poses_the_arm_can_take": {
            "poses": SAMPLED_POSES,
            "joint_settings_drawn": tries,
            "largest_tilt_from_straight_down_deg": SAMPLED_TILT_DEG,
            "reached_means": {"tip_mm": TIP_MM, "turn_deg": TILT_DEG,
                              "inside_the_joint_limits": True},
            "ways": sampled_summary,
        },
    }
    result_file.parent.mkdir(parents=True, exist_ok=True)
    result_file.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {result_file}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
