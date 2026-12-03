"""How exactly does the twin's gripper arrive where LeRobot's kinematics sends it? Step 2 of GAP_PLAN.md.

Run from the workshop folder with .venv-placo (scripts/setup_placo_env.sh), PYTHONPATH=src:
    move_to_places_on_the_twin.py <output folder of arm_poses_from_the_scene.py>
        <result of lerobot_ik_on_the_twin.py> <result .json> [<places per side> [<way> [<ix>,<iy>]]]

<way> is "fresh" (every height is approached with the planned joints as they are) or
"carried" (what the corrections at one height added to the command is kept on the way
down to the next height of the same place). With <ix>,<iy> only that one place of the
grid is run (a trial).

No model is run and no product file is changed. The scene stack2-recording-rig is driven
through the product's client (so101_smolvla.sapien_env_client). Every test starts from
the recorded start pose START_STATE with the two cubes put on two far corners of the
reachable square, out of the arm's way; a cube that moves is reported.

The solver is LeRobot's RobotKinematics on the robot description the scene uses, aimed at
the frame gripper_frame_link, used under the four conditions Step 0 found:
  1. as a follower: a forward call on the joints a call starts from, targets STEP_M apart
     on a straight line, every call starting from the answer before it;
  2. of the two equal jaw directions (the gripper turned half a turn about its approach
     axis) the one that keeps the wrist roll farther from its limits;
  3. the last answer is checked with the forward kinematics, and a plan that misses the
     target or leaves the joint limits is refused;
  4. only straight-down targets are asked here, so far places are refused, not tilted.

Targets: <places per side> x <places per side> places over the reachable square, at three
heights of the frame (the red cube's centre when it is carried above the blue cube, when
it stands on the blue cube, and when it stands on the table), the line between the
fingertips in each of JAW_DIRECTIONS_DEG. Per place and direction the arm goes from the
start pose to the highest height that has a plan, straight down to the next, and to the
lowest, then back to the start pose (in joints; no solver is needed between two known
joint settings).

The joint targets are fed no faster than the simulator's own limit for a control step
(so101_sim/robots/so101_kit_slow.py: the real arm's measured joint speeds times its
SPEED_SCALE), read from that file. The scene's absolute joint mode has no limit of its own.

Where the gripper is comes from the scene's fact simulated_arm_deg (the arm's joint
angles after every step) through LeRobot's forward kinematics; Step 0 found that within
0.0002 mm of the scene's own link place, and the stored steps of Step 0 are checked again
here first. The scene's facts hold no gripper place.

Measured at every target:
  on the way   how far the frame strays from the planned straight line, and how far it
               still is from the target when the last joint target has been sent;
  at rest      how far the frame is from the target, sideways and below, and how far each
               joint reads behind its command. "At rest": REST_READINGS successive
               readings of every arm joint within REST_DEG. (The scene's own robot_static
               only says that no joint is faster than 0.15 rad/s.) An arm that is not at
               rest after MAX_HOLD_STEPS steps is counted as not arrived, and the place
               is left.
  corrected    the same after each of CORRECTIONS rounds in which the command is raised
               by what the reading stayed behind the planned joints, then held to rest.

Found with the way "fresh" on 2026-12-03: at the lowest height the uncorrected arm hangs
so low at the farther places that the gripper rests on the table, and corrections against
that contact add up until the arm comes free and overshoots. The way "carried" is what a
stack move would do: correct above, keep the correction on the way down.

Refuses to overwrite its result file.
"""

from __future__ import annotations

import ast
import importlib.metadata as metadata
import json
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from lerobot.model.kinematics import RobotKinematics
from so101_smolvla.sapien_config import SAPIEN_SOURCE
from so101_smolvla.sapien_env_client import SapienPolicyEnvironment
from so101_smolvla.stack_recording_rig import ARM_JOINTS, RECORDING_RIG

TASK = "stack2-recording-rig"
FRAME = "gripper_frame_link"
SEED = 0
START_STATE = 0
HORIZON = 6000
FORWARD_MM = 0.5
STEP_M = 0.005
SETTLE_CALLS = 5
ORIENTATION_WEIGHT = 0.01
JAW_DIRECTIONS_DEG = (0, 90)
CARRY_ABOVE_PLACE_M = 0.07
TIP_MM, TILT_DEG, JAW_DEG = 2.0, 3.0, 5.0
LIMIT_DEG = 1e-3
REST_DEG = 0.005
REST_READINGS = 5
MAX_HOLD_STEPS = 300
CORRECTIONS = 3
WAYS = ("fresh", "carried")
CUBE_MOVED_MM = 0.5
# The state is the simulated angle less the zero point, handed out in single precision.
STATE_DEG = 1e-2
DOWN = np.array([0.0, 0.0, -1.0])


def angle_deg(one: np.ndarray, other: np.ndarray) -> float:
    cosine = one @ other / (np.linalg.norm(one) * np.linalg.norm(other))
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def spread(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": int(array.size),
        "median": round(float(np.median(array)), 3),
        "95th_percentile": round(float(np.percentile(array, 95)), 3),
        "largest": round(float(array.max()), 3),
    }


def speed_limit_deg_per_step() -> tuple[np.ndarray, dict]:
    """The simulator's limit on an arm joint's change in one control step, from its source file.

    The file cannot be imported here (it loads the simulator), so its three assignments are read.
    """
    source = SAPIEN_SOURCE / "so101_sim" / "robots" / "so101_kit_slow.py"
    wanted = ("SIM_FPS", "SPEED_SCALE", "REAL_P95_DEG_PER_S")
    read = {}
    for node in ast.parse(source.read_text(encoding="utf-8")).body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name) and node.targets[0].id in wanted):
            read[node.targets[0].id] = ast.literal_eval(node.value)
    if set(read) != set(wanted):
        raise SystemExit(f"{source} does not assign all of {wanted}; found {sorted(read)}")
    limit = np.array([read["REAL_P95_DEG_PER_S"][joint] * read["SPEED_SCALE"] / read["SIM_FPS"]
                      for joint in ARM_JOINTS], dtype=np.float64)
    return limit, {**read, "file": str(source)}


def off_the_line(places: list[np.ndarray], begin: np.ndarray, end: np.ndarray) -> tuple[float, float]:
    """Largest distance of the places from the straight piece begin-end, and largest drop below it, mm."""
    along = end - begin
    length = float(along @ along)
    farthest = lowest = 0.0
    for place in places:
        share = 0.0 if length == 0.0 else float(np.clip((place - begin) @ along / length, 0.0, 1.0))
        nearest = begin + share * along
        farthest = max(farthest, float(np.linalg.norm(place - nearest)))
        lowest = max(lowest, float(nearest[2] - place[2]))
    return 1000.0 * farthest, 1000.0 * lowest


class Arm:
    """The twin's arm: commanded in simulated joint degrees, read from the scene's facts."""

    def __init__(self, env: SapienPolicyEnvironment, zero_deg: np.ndarray, per_step: np.ndarray,
                 layout: dict[str, list[float]]) -> None:
        self.env, self.zero_deg, self.per_step, self.layout = env, zero_deg, per_step, layout
        self.total_steps = 0
        self.resets = 0

    def start(self) -> np.ndarray:
        """A new test; the simulated joint angles of its start pose, which is the first command."""
        observation = self.env.reset(SEED, stack_replay={"state_index": START_STATE, "layout": self.layout})
        self.resets += 1
        facts = self.env.facts
        for colour, place in self.layout.items():
            if np.abs(np.asarray(facts["initial_layout"][colour]) - np.asarray(place)).max() > 1e-9:
                raise SystemExit(f"the scene put the {colour} cube at {facts['initial_layout'][colour]}, "
                                 f"not at {place}")
        state = np.asarray(facts["initial_state_real"], dtype=np.float64)
        self.gripper = float(state[-1])
        self.command = state[: len(ARM_JOINTS)] + self.zero_deg
        self.cubes_at_start = {colour: np.asarray(place, dtype=np.float64)
                               for colour, place in facts["cube_positions"].items()}
        self.cube_moved_mm = 0.0
        self.steps = 0
        self._read(observation.state, facts)
        return self.command.copy()

    def _read(self, state: np.ndarray, facts: dict) -> np.ndarray:
        reading = np.asarray(facts["simulated_arm_deg"], dtype=np.float64)
        differs = float(np.abs(np.asarray(state)[: len(ARM_JOINTS)] + self.zero_deg - reading).max())
        if differs > STATE_DEG:
            raise SystemExit(f"the state plus the zero points is {differs:.4f} degrees from the scene's "
                             "simulated_arm_deg; the joint numbers are not understood")
        for colour, place in facts["cube_positions"].items():
            moved = 1000.0 * float(np.linalg.norm(np.asarray(place) - self.cubes_at_start[colour]))
            self.cube_moved_mm = max(self.cube_moved_mm, moved)
        return reading

    def step(self) -> np.ndarray:
        """One control step with the command as it stands; the arm's simulated joint angles after it."""
        if self.steps >= HORIZON:
            raise SystemExit(f"{HORIZON} steps in one test; the test was built for no more")
        outcome = self.env.step(np.concatenate([self.command - self.zero_deg, [self.gripper]]))
        self.steps += 1
        self.total_steps += 1
        if outcome.terminated or outcome.truncated:
            raise SystemExit(f"the scene ended the test at step {self.steps} "
                             f"(terminated {outcome.terminated}, truncated {outcome.truncated})")
        return self._read(outcome.observation.state, outcome.facts)

    def move(self, rows: list[np.ndarray]) -> list[np.ndarray]:
        """Feed the joint rows one after another, no joint faster than its limit; the readings."""
        readings = []
        for row in rows:
            begin = self.command.copy()
            passes = int(np.ceil((np.abs(row - begin) / self.per_step).max()))
            for number in range(1, passes + 1):
                self.command = begin + (row - begin) * number / passes
                readings.append(self.step())
        return readings

    def hold(self) -> tuple[int | None, np.ndarray]:
        """Step with the command unchanged until the arm is at rest; the steps taken (None: never), the reading."""
        last: deque[np.ndarray] = deque(maxlen=REST_READINGS)
        for count in range(1, MAX_HOLD_STEPS + 1):
            last.append(self.step())
            if len(last) == REST_READINGS and float(np.ptp(np.stack(last), axis=0).max()) <= REST_DEG:
                return count, last[-1]
        return None, last[-1]


def main(poses_folder: str, solver_result: str, result_name: str, per_side: str = "5",
         way: str = "fresh", only: str | None = None) -> None:
    folder, result_file, side = Path(poses_folder), Path(result_name), int(per_side)
    if way not in WAYS:
        raise SystemExit(f"the way is one of {WAYS}, not {way!r}")
    if result_file.exists():
        raise SystemExit(f"{result_file} exists; choose another name")
    facts = json.loads((folder / "arm-poses.json").read_text())
    stored = np.load(folder / "arm-poses.npz")
    solver_facts = json.loads(Path(solver_result).read_text())
    if tuple(facts["arm_joints"]) != ARM_JOINTS:
        raise SystemExit(f"{folder} is about the joints {facts['arm_joints']}, the scene has {ARM_JOINTS}")
    if solver_facts["frame"] != FRAME or solver_facts["urdf"] != facts["urdf"]:
        raise SystemExit(f"{solver_result} is about another frame or robot description")
    arm_joints = list(ARM_JOINTS)
    roll = arm_joints.index("wrist_roll")
    limits = np.degrees(np.asarray(facts["joint_limits_rad"], dtype=np.float64)[: len(arm_joints)])
    low, high = limits[:, 0], limits[:, 1]
    frame = RobotKinematics(facts["urdf"], FRAME, arm_joints)
    approach = np.asarray(solver_facts["approach_axis_in_the_frame"], dtype=np.float64)
    jaw = np.asarray(solver_facts["fingertip_line_in_the_frame"], dtype=np.float64)
    approach, jaw = approach / np.linalg.norm(approach), jaw / np.linalg.norm(jaw)
    in_frame = np.column_stack([approach, jaw, np.cross(approach, jaw)])
    zero_deg = np.degrees(np.asarray(RECORDING_RIG.arm_zero_points_rad, dtype=np.float64))
    per_step, speed_source = speed_limit_deg_per_step()

    def forward(joints_deg: np.ndarray) -> np.ndarray:
        return np.array(frame.forward_kinematics(np.asarray(joints_deg, dtype=np.float64)), dtype=np.float64)

    def solve(current: np.ndarray, target: np.ndarray) -> np.ndarray:
        # The forward call puts the solver's model at the joints the call starts from (Step 0, 10.3 b).
        frame.forward_kinematics(current)
        return np.asarray(frame.inverse_kinematics(current, target, 1.0, ORIENTATION_WEIGHT),
                          dtype=np.float64)[: len(arm_joints)]

    def inside(angles: np.ndarray) -> bool:
        return bool(np.all(angles >= low - LIMIT_DEG) and np.all(angles <= high + LIMIT_DEG))

    def against(angles: np.ndarray, target: np.ndarray) -> dict:
        """Where these joint angles have the frame, against the target pose."""
        pose = forward(angles)
        away = pose[:3, 3] - target[:3, 3]
        line = pose[:3, :3] @ jaw
        line[2] = 0.0
        return {
            "distance_mm": 1000.0 * float(np.linalg.norm(away)),
            "sideways_mm": 1000.0 * float(np.linalg.norm(away[:2])),
            "below_mm": -1000.0 * float(away[2]),
            "tilt_deg": angle_deg(pose[:3, :3] @ approach, DOWN),
            "jaw_deg": angle_deg(line, target[:3, :3] @ jaw) if np.linalg.norm(line) > 1e-9 else 180.0,
        }

    def straight_down(direction_deg: float) -> np.ndarray:
        line = np.array([np.cos(np.radians(direction_deg)), np.sin(np.radians(direction_deg)), 0.0])
        return np.column_stack([DOWN, line, np.cross(DOWN, line)]) @ in_frame.T

    def plan(begin: np.ndarray, target: np.ndarray) -> tuple[list[np.ndarray], float]:
        """Joint rows along a straight line from where `begin` has the frame; the largest miss on the way, mm."""
        begin_pose = forward(begin)
        far = float(np.linalg.norm(target[:3, 3] - begin_pose[:3, 3]))
        pieces = max(1, int(np.ceil(far / STEP_M)))
        turns = Slerp([0.0, 1.0], Rotation.from_matrix([begin_pose[:3, :3], target[:3, :3]]))
        rows, angles, on_the_way_mm = [], np.asarray(begin, dtype=np.float64), 0.0
        for piece in range(1, pieces + 1):
            share = piece / pieces
            waypoint = np.eye(4)
            waypoint[:3, 3] = begin_pose[:3, 3] + share * (target[:3, 3] - begin_pose[:3, 3])
            waypoint[:3, :3] = turns(share).as_matrix()
            angles = solve(angles, waypoint)
            rows.append(angles)
            on_the_way_mm = max(on_the_way_mm, against(angles, waypoint)["distance_mm"])
        for _ in range(SETTLE_CALLS):
            angles = solve(angles, target)
        rows.append(angles)
        return rows, on_the_way_mm

    # The stored steps of Step 0 once more, in this environment: LeRobot's forward kinematics
    # against the scene's own place of the frame.
    apart_mm = [1000.0 * float(np.linalg.norm(forward(angles)[:3, 3] - scene[:3, 3]))
                for angles, scene in zip(np.degrees(stored["joints_rad"][:, : len(arm_joints)]), stored[FRAME])]
    print(f"forward kinematics against the scene, {len(apart_mm)} stored steps: "
          f"at most {max(apart_mm):.4f} mm apart", flush=True)
    if max(apart_mm) > FORWARD_MM:
        raise SystemExit(f"LeRobot's {FRAME} is up to {max(apart_mm):.3f} mm from the scene's")

    table = float(facts["table_height_m"])
    sizes = facts["cube_sizes_m"]
    on_cube = table + sizes["blue"] + sizes["red"] / 2.0
    heights = {   # from the highest down
        "carried above the blue cube": on_cube + CARRY_ABOVE_PLACE_M,
        "red cube on the blue cube": on_cube,
        "red cube on the table": table + sizes["red"] / 2.0,
    }
    centre = np.asarray(facts["reachable_square_m"]["centre"], dtype=np.float64)
    half = np.asarray(facts["reachable_square_m"]["half_extent"], dtype=np.float64)
    xs = np.linspace(centre[0] - half[0], centre[0] + half[0], side)
    ys = np.linspace(centre[1] - half[1], centre[1] + half[1], side)
    layout = {"red": [float(centre[0] + half[0]), float(centre[1] + half[1])],
              "blue": [float(centre[0] + half[0]), float(centre[1] - half[1])]}
    places = [(ix, iy) for ix in range(side) for iy in range(side)]
    if only is not None:
        places = [tuple(int(part) for part in only.split(","))]

    def plan_chain(home: np.ndarray, x: float, y: float, direction: int) -> list[dict]:
        """For each height from the highest down: the joint rows to it from the plan before, or why not."""
        entries, at, used = [], home, None
        for name, z in heights.items():
            candidates = (direction, direction + 180) if used is None else (used, (used + 180) % 360)
            best, misses = None, {}
            for candidate in candidates:
                target = np.eye(4)
                target[:3, 3] = (x, y, z)
                target[:3, :3] = straight_down(candidate)
                rows, on_the_way_mm = plan(at, target)
                found = against(rows[-1], target)
                reached = (found["distance_mm"] <= TIP_MM and found["tilt_deg"] <= TILT_DEG
                           and found["jaw_deg"] <= JAW_DEG and all(inside(row) for row in rows))
                misses[str(candidate)] = {key: round(value, 3) for key, value in found.items()}
                if not reached:
                    continue
                margin = float(min(rows[-1][roll] - low[roll], high[roll] - rows[-1][roll]))
                if best is None or margin > best["wrist_roll_from_its_limit_deg"]:
                    best = {"rows": rows, "target": target, "jaw_direction_used_deg": candidate,
                            "wrist_roll_from_its_limit_deg": margin, "plan": found,
                            "plan_largest_miss_on_the_way_mm": on_the_way_mm,
                            "begin_place": forward(at)[:3, 3]}
                if used is not None:
                    break   # the jaw direction of the height above is kept when it reaches
            entry = {"height": name, "z_m": z, "jaw_direction_asked_deg": direction}
            if best is None:
                entries.append({**entry, "status": "no plan", "misses": misses})
                continue
            entries.append({**entry, **best})
            at, used = best["rows"][-1], best["jaw_direction_used_deg"]
        return entries

    rows_out, home_rests, home_returns = [], [], []
    started = time.monotonic()
    env = SapienPolicyEnvironment(horizon=HORIZON, task_mode=TASK)
    try:
        arm = Arm(env, zero_deg, per_step, layout)

        def at_home() -> np.ndarray:
            """A new test held at its start pose until at rest; the start pose's simulated joint angles."""
            home = arm.start()
            steps, reading = arm.hold()
            if steps is None:
                raise SystemExit(f"the arm is not at rest {MAX_HOLD_STEPS} steps after the start of a test")
            supported = env.facts["table_supported"]
            if arm.cube_moved_mm > CUBE_MOVED_MM or not all(supported.values()):
                raise SystemExit(f"the cubes do not rest where they were put: moved {arm.cube_moved_mm:.2f} mm, "
                                 f"on the table {supported}")
            hangs = forward(reading)[:3, 3] - forward(home)[:3, 3]
            home_rests.append({"steps_to_rest": steps, "reading": reading,
                               "behind_command_deg": (home - reading).tolist(),
                               "frame_from_its_commanded_place_mm": 1000.0 * float(np.linalg.norm(hangs)),
                               "frame_below_its_commanded_place_mm": -1000.0 * float(hangs[2])})
            return home

        home = at_home()
        fresh = True
        print(f"start pose (simulated degrees) {np.round(home, 2).tolist()}, at rest after "
              f"{home_rests[0]['steps_to_rest']} steps, frame {home_rests[0]['frame_below_its_commanded_place_mm']:.2f} "
              f"mm below its commanded place; cubes at {layout}; way {way!r}", flush=True)

        for ix, iy in places:
            x, y = float(xs[ix]), float(ys[iy])
            chains = {direction: plan_chain(home, x, y, direction) for direction in JAW_DIRECTIONS_DEG}
            where = {"ix": ix, "iy": iy, "x_m": round(x, 4), "y_m": round(y, 4)}
            if not any("rows" in entry for chain in chains.values() for entry in chain):
                for chain in chains.values():
                    rows_out.extend({**where, **entry} for entry in chain)
                print(f"place {ix},{iy} ({x:.3f}, {y:.3f}): no plan at any height", flush=True)
                continue
            if not fresh:
                if np.abs(at_home() - home).max() > 1e-9:
                    raise SystemExit("a new test did not start from the same start pose")
            fresh = False
            left = False
            for direction, chain in chains.items():
                # What the corrections at the height above added to the command (way "carried").
                offset, first_height = np.zeros(len(arm_joints)), True
                for entry in chain:
                    if "rows" not in entry:
                        rows_out.append({**where, **entry})
                        continue
                    target, planned = entry["target"], entry["rows"][-1]
                    moved_before = arm.cube_moved_mm
                    readings = arm.move([joints + offset for joints in entry["rows"]])
                    track = [forward(reading)[:3, 3] for reading in readings]
                    farthest_mm, lowest_mm = off_the_line(track, entry["begin_place"], target[:3, 3])
                    row = {**where, "height": entry["height"], "z_m": entry["z_m"],
                           "first_height_of_its_chain": first_height,
                           "offset_on_the_way_deg": np.round(offset, 3).tolist(),
                           "jaw_direction_asked_deg": direction,
                           "jaw_direction_used_deg": entry["jaw_direction_used_deg"],
                           "wrist_roll_from_its_limit_deg": round(entry["wrist_roll_from_its_limit_deg"], 2),
                           "plan": {key: round(value, 3) for key, value in entry["plan"].items()},
                           "plan_largest_miss_on_the_way_mm": round(entry["plan_largest_miss_on_the_way_mm"], 3),
                           "line_mm": round(1000.0 * float(np.linalg.norm(target[:3, 3] - entry["begin_place"])), 1),
                           "steps_on_the_way": len(readings),
                           "farthest_from_the_line_mm": round(farthest_mm, 2),
                           "lowest_below_the_line_mm": round(lowest_mm, 2),
                           "from_the_target_when_the_last_joint_target_is_sent_mm": (
                               round(1000.0 * float(np.linalg.norm(track[-1] - target[:3, 3])), 2)
                               if track else None),
                           "planned_deg": np.round(planned, 3).tolist(), "arrivals": []}
                    for correction in range(CORRECTIONS + 1):
                        if correction:
                            arm.move([arm.command + (planned - reading)])
                        steps, reading = arm.hold()
                        row["arrivals"].append({
                            "corrections": correction, "steps_to_rest": steps,
                            **{key: round(value, 3) for key, value in against(reading, target).items()},
                            "behind_command_deg": np.round(arm.command - reading, 3).tolist(),
                            "behind_plan_deg": np.round(planned - reading, 3).tolist()})
                        if steps is None:
                            break
                    row["cube_moved_mm"] = round(arm.cube_moved_mm, 3)
                    row["a_cube_moved_in_this_move"] = arm.cube_moved_mm - moved_before > CUBE_MOVED_MM
                    row["status"] = "not at rest" if row["arrivals"][-1]["steps_to_rest"] is None else "arrived"
                    rows_out.append(row)
                    first, last = row["arrivals"][0], row["arrivals"][-1]
                    print(f"place {ix},{iy} ({x:.3f}, {y:.3f}) {entry['height']}, jaw {direction}: {row['status']}; "
                          f"{len(readings)} steps on the way, up to {farthest_mm:.1f} mm off the line; at rest "
                          f"{first['distance_mm']:.2f} mm from the target ({first['below_mm']:.2f} below), after "
                          f"{last['corrections']} corrections {last['distance_mm']:.2f} mm", flush=True)
                    if row["status"] != "arrived":
                        left = True
                        break
                    first_height = False
                    if way == "carried":
                        offset = arm.command - planned
                if left:
                    break
                arm.move([home])
                steps, reading = arm.hold()
                if steps is None:
                    print(f"place {ix},{iy}: not at rest back at the start pose; the place is left", flush=True)
                    home_returns.append({**where, "steps_to_rest": None})
                    break
                home_returns.append({**where, "steps_to_rest": steps,
                                     "largest_joint_difference_from_the_first_rest_deg": float(
                                         np.abs(reading - home_rests[-1]["reading"]).max())})
        total_steps, resets = arm.total_steps, arm.resets
    finally:
        env.close()
    seconds = time.monotonic() - started

    with_a_plan = [row for row in rows_out if row["status"] != "no plan"]
    arrived = [row for row in with_a_plan if row["status"] == "arrived"]

    def after(rows: list[dict], corrections: int) -> dict:
        taken = [row["arrivals"][corrections] for row in rows]
        return {"distance_mm": spread([a["distance_mm"] for a in taken]),
                "sideways_mm": spread([a["sideways_mm"] for a in taken]),
                "below_mm": spread([a["below_mm"] for a in taken]),
                "tilt_deg": spread([a["tilt_deg"] for a in taken]),
                "steps_to_rest": spread([float(a["steps_to_rest"]) for a in taken])}

    summary = {
        "targets_asked": len(rows_out),
        "with_a_plan": len(with_a_plan),
        "arrived_at_rest": len(arrived),
        "not_at_rest": len(with_a_plan) - len(arrived),
        "with_a_plan_by_height": {name: sum(1 for row in with_a_plan if row["height"] == name) for name in heights},
        "moves_in_which_a_cube_moved": sum(1 for row in with_a_plan if row["a_cube_moved_in_this_move"]),
        "at_rest_before_any_correction_by_place_in_the_chain": {
            "first height of a chain": after([row for row in arrived if row["first_height_of_its_chain"]], 0),
            **{f"below it, {name}": after([row for row in arrived
                                           if not row["first_height_of_its_chain"] and row["height"] == name], 0)
               for name in heights}},
        "at_rest_by_corrections": {str(c): after(arrived, c) for c in range(CORRECTIONS + 1)},
        "at_rest_by_height_and_corrections": {
            name: {str(c): after([row for row in arrived if row["height"] == name], c)
                   for c in (0, 1, CORRECTIONS)}
            for name in heights},
        "behind_command_at_rest_deg_by_joint": {
            joint: spread([abs(row["arrivals"][0]["behind_command_deg"][index]) for row in arrived])
            for index, joint in enumerate(arm_joints)},
        "on_the_way": {
            "line_mm": spread([row["line_mm"] for row in with_a_plan]),
            "steps": spread([float(row["steps_on_the_way"]) for row in with_a_plan]),
            "farthest_from_the_line_mm": spread([row["farthest_from_the_line_mm"] for row in with_a_plan]),
            "lowest_below_the_line_mm": spread([row["lowest_below_the_line_mm"] for row in with_a_plan]),
            "from_the_target_when_the_last_joint_target_is_sent_mm": spread(
                [row["from_the_target_when_the_last_joint_target_is_sent_mm"] for row in with_a_plan
                 if row["from_the_target_when_the_last_joint_target_is_sent_mm"] is not None]),
        },
        "start_pose_at_rest": {
            "tests": len(home_rests),
            "steps_to_rest": spread([float(rest["steps_to_rest"]) for rest in home_rests]),
            "frame_from_its_commanded_place_mm": spread(
                [rest["frame_from_its_commanded_place_mm"] for rest in home_rests]),
            "frame_below_its_commanded_place_mm": spread(
                [rest["frame_below_its_commanded_place_mm"] for rest in home_rests]),
            "behind_command_deg_first_test": np.round(home_rests[0]["behind_command_deg"], 3).tolist(),
        },
        "back_at_the_start_pose": {
            "returns": len(home_returns),
            "not_at_rest": sum(1 for back in home_returns if back["steps_to_rest"] is None),
            "largest_joint_difference_from_the_first_rest_deg": spread(
                [back["largest_joint_difference_from_the_first_rest_deg"] for back in home_returns
                 if back["steps_to_rest"] is not None]),
        },
        "steps": total_steps, "tests": resets, "seconds": round(seconds, 1),
        "ms_per_step": round(1000.0 * seconds / total_steps, 1) if total_steps else None,
    }
    result = {
        "task": TASK, "frame": FRAME, "urdf": facts["urdf"], "poses": str(folder), "solver_result": solver_result,
        "packages": {name: metadata.version(name) for name in ("lerobot", "placo", "numpy", "scipy")},
        "environment_seed": SEED, "start_state": START_STATE, "cubes_put_at_m": layout,
        "forward_against_the_scene_largest_mm": round(max(apart_mm), 4),
        "joint_zero_points_deg": zero_deg.tolist(),
        "speed_limit_deg_per_step": dict(zip(arm_joints, np.round(per_step, 4).tolist())),
        "speed_limit_source": speed_source,
        "heights_m": heights, "places_x_m": np.round(xs, 4).tolist(), "places_y_m": np.round(ys, 4).tolist(),
        "jaw_directions_deg": list(JAW_DIRECTIONS_DEG),
        "a_plan_means": {"tip_mm": TIP_MM, "tilt_deg": TILT_DEG, "jaw_deg": JAW_DEG,
                         "every_row_inside_the_joint_limits": True, "line_pieces_m": STEP_M,
                         "orientation_weight": ORIENTATION_WEIGHT},
        "at_rest_means": {"successive_readings": REST_READINGS, "within_deg": REST_DEG,
                          "at_most_steps": MAX_HOLD_STEPS},
        "corrections": CORRECTIONS,
        "correction_on_the_way_down": way,
        "summary": summary,
        "rows": [{key: value for key, value in row.items()
                  if key not in ("rows", "target", "begin_place")} for row in rows_out],
    }
    result_file.parent.mkdir(parents=True, exist_ok=True)
    result_file.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")

    def headline(label: str, part: dict) -> None:
        far, low = part["distance_mm"], part["below_mm"]
        if far is None:
            print(f"{label}: no targets", flush=True)
            return
        print(f"{label}: {far['count']} targets, from the target median {far['median']} mm, 95th percentile "
              f"{far['95th_percentile']}, largest {far['largest']}; below it median {low['median']}, "
              f"largest {low['largest']}", flush=True)

    # The whole summary is in the result file; these lines are its headlines.
    print(f"way {way!r}: {summary['with_a_plan']} of {summary['targets_asked']} targets with a plan, "
          f"{summary['arrived_at_rest']} arrived at rest, a cube moved in "
          f"{summary['moves_in_which_a_cube_moved']} moves; {total_steps} steps, {resets} tests, "
          f"{seconds:.0f} s", flush=True)
    for label, part in summary["at_rest_before_any_correction_by_place_in_the_chain"].items():
        headline(f"before any correction, {label}", part)
    for name, by_corrections in summary["at_rest_by_height_and_corrections"].items():
        for corrections, part in by_corrections.items():
            headline(f"{name}, after {corrections} corrections", part)
    print(f"wrote {result_file}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
