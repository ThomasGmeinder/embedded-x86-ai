"""Asks CaP-X's inverse-kinematics solver alone, without simulator, for a grid
of hand targets of the cube tasks, and counts how often the answer misses the
target. It runs INSIDE the Ryzers image, on CaP-X's own solver functions
(capx/serving/launch_pyroki_server.py and
capx/integrations/motion/pyroki_snippets) in this process; no server is
started.

Why: asked without a previous answer, the solver starts its search from the
middle of every joint's range (pyroki's Robot.from_urdf, default_joint_cfg
not given) and nothing in the search prefers a posture. For some targets it
ends with two wrist joints on the bounds the server keeps from the joint
limits, and the hand then stays millimeters off (one trial of 6 December
2026, runs/capx-gpt-oss-fixes-solver-patch-20261206-152951). The check asks
the same targets in the ways listed in WAYS. Each is made of parts CaP-X
has:

  the robot model   "released": as the server builds it (search started
                    mid-range). "start home" / "start reset": with the
                    solver library's own setting for the start of a search
                    (default_joint_cfg) set to a posture.
  previous answer   of the first question: none (as CaP-X's cube interface),
                    or a posture (as CaP-X's LIBERO interface, which begins
                    with the arm's joints).
  once or again     asked once (as released), or asked again with CaP-X's
                    own repeat function (solve_ik_with_convergence, 15
                    questions at most), as the repair patch asks.
  the search        "server": the server's two functions as they are.
                    "previous": the server's function for a question with a
                    previous answer, with its parameter initial_cfg (which
                    the server never passes) set to that previous answer, so
                    the search starts there. "rest": CaP-X's solve_ik_rest,
                    which its R1Pro interface uses, with the search started
                    at the previous answer and rest weight 0.

The two postures: "home" is the joints of FrankaControlApi.home_pose, read
from its source. "reset" is home with joint 7 half a turn back, which is
what the cube tasks' reset does to the arm (robosuite_cubes.py:127,
qpos[6] -= np.pi); it stands for the arm's joints at the start of a trial.

A target is the hand straight down, turned about the vertical, over a point
of the table area: the link CaP-X asks for stands 0.107 m above the point
(its TCP offset, control.py:56). An answer misses its target when the link
is 1 mm or more off sideways or in height, or turned 1 degree or more away
from the orientation asked. A target counts as reachable when at least one
way did not miss it, and each way's misses are counted among the reachable
targets.

Two passes over the grid: "first" asks every target as the first question of
a run. "chain" asks the targets one after the other, each way keeping its
own last answer as the previous answer, as a run does; the hand's turn runs
up at one point and down at the next (chain_order). The six targets of
that trial are asked as a chain as well, with the trial's grasp orientation
for all six (the orientation of the later five is not in the log).

Usage, in the image:
  python3 /root/.cache/capx_solver_start_check.py [--stride N] [--widest-turn D]
--stride N asks every N-th grid target only (for timing a few first).
--widest-turn D asks only the hand turns of at most D degrees either way
(the workshop's straight-down grasp turns the hand by -45 to 45 degrees).

Exit status 0 when all targets were asked; the counts are the result.
"""

import argparse
import math
import re
import sys
import time
from collections import Counter

import numpy as np

HAND_ABOVE_POINT_M = 0.107
OFF_FROM_MM = 1.0
OFF_FROM_DEGREES = 1.0
ON_BOUND_WITHIN_RAD = 0.002
FINGER_START_M = 0.02
QUESTIONS_AT_MOST = 15
GRID_X = tuple(round(0.40 + 0.05 * i, 2) for i in range(7))
GRID_Y = tuple(round(-0.20 + 0.10 * i, 2) for i in range(5))
GRID_POINT_Z = (-0.10, 0.00)
GRID_TURN_DEGREES = tuple(range(-90, 91, 15))
# The six points of the trial of 6 December 2026 (its IK lines, "asked") and
# the hand's turn of its grasp ("hand turned -36 degrees").
TRIAL_POINTS = (
    (0.4597, 0.0455, -0.0013), (0.4597, 0.0455, -0.1013), (0.4597, 0.0455, 0.0987),
    (0.4984, -0.0844, 0.0504), (0.4984, -0.0844, -0.0496), (0.4984, -0.0844, 0.0504),
)
TRIAL_TURN_DEGREES = -36.0
# name, robot model, previous answer of the first question, asked again, the search.
WAYS = (
    ("released", "released", "none", False, "server"),
    ("released, again (the patch)", "released", "none", True, "server"),
    ("start home", "start home", "none", False, "server"),
    ("start reset", "start reset", "none", False, "server"),
    ("start reset, again", "start reset", "none", True, "server"),
    ("previous home, again", "released", "home", True, "server"),
    ("previous reset, again", "released", "reset", True, "server"),
    ("search from previous", "released", "reset", False, "previous"),
    ("search from previous, again", "released", "reset", True, "previous"),
    ("rest solver from previous", "released", "reset", False, "rest"),
)
NAME_WIDTH = max(len(way[0]) for way in WAYS)


def down_quaternion(turn_degrees: float) -> np.ndarray:
    """w, x, y, z of the hand straight down, turned about the vertical; the
    form of this workshop's straight-down grasp (-36 degrees gives
    0, 0.30901699, 0.95105652, 0 in the trial's log)."""
    half = math.radians(turn_degrees) / 2.0
    return np.array([0.0, -math.sin(half), math.cos(half), 0.0])


def target(point, turn_degrees: float) -> np.ndarray:
    """What CaP-X sends its solver for the hand straight down over a point:
    w, x, y, z and the place of the link, 0.107 m above the point."""
    x, y, z = point
    return np.concatenate([down_quaternion(turn_degrees), [x, y, z + HAND_ABOVE_POINT_M]])


def grid_cells(stride: int = 1, widest_turn: int = 90) -> list[tuple]:
    """Every x, y, point height and hand turn of the grid, the turn changing
    fastest; only the turns of at most widest_turn degrees either way."""
    every = [(x, y, z, turn) for x in GRID_X for y in GRID_Y for z in GRID_POINT_Z
             for turn in GRID_TURN_DEGREES if abs(turn) <= widest_turn]
    return every[::stride]


def grid_targets(stride: int = 1, widest_turn: int = 90) -> list[np.ndarray]:
    return [target((x, y, z), turn) for x, y, z, turn in grid_cells(stride, widest_turn)]


def chain_order(cells: list[tuple]) -> list[int]:
    """The order in which a chain walks the grid: the hand's turn runs up at
    one point and down at the next, so that no step turns the hand by more
    than the grid's spacing where the point stays, and never from one end of
    the turns to the other."""
    points = {}
    for index, (x, y, z, _) in enumerate(cells):
        points.setdefault((x, y, z), []).append(index)
    order = []
    for number, indices in enumerate(points.values()):
        by_turn = sorted(indices, key=lambda index: cells[index][3])
        order.extend(by_turn if number % 2 == 0 else reversed(by_turn))
    return order


def misses_by(rows: list[dict], labels: list) -> str:
    """How many targets were missed, for each label that has a miss."""
    counts = Counter(label for row, label in zip(rows, labels) if missed(row))
    return ", ".join(f"{label}: {count}" for label, count in sorted(counts.items())) or "none"


def trial_targets() -> list[np.ndarray]:
    return [target(point, TRIAL_TURN_DEGREES) for point in TRIAL_POINTS]


def home_joints(source: str) -> np.ndarray:
    """The seven joint values of CaP-X's home posture, from the source of
    FrankaControlApi.home_pose (its np.array literal; commented lines are
    not read)."""
    body = "\n".join(line for line in source.splitlines() if not line.strip().startswith("#"))
    found = re.search(r"np\.array\(\s*\[(.*?)\]", body, re.DOTALL)
    if found is None:
        raise ValueError("no np.array literal in the source of home_pose")
    values = [float(value) for value in found.group(1).split(",") if value.strip()]
    if len(values) != 7:
        raise ValueError(f"home_pose holds {len(values)} joint values, not 7")
    return np.array(values)


def reset_joints(home: np.ndarray) -> np.ndarray:
    """The arm's joints after the cube tasks' reset: home with joint 7 half a
    turn back (robosuite_cubes.py:127, qpos[6] -= np.pi)."""
    joints = np.array(home, dtype=float)
    joints[6] -= math.pi
    return joints


def on_bound(joints, lower, upper) -> list[int]:
    """The joints (1 to 7) that stand on a bound or past it."""
    joints, lower, upper = (np.asarray(value, dtype=float)[:7] for value in (joints, lower, upper))
    hit = (joints <= lower + ON_BOUND_WITHIN_RAD) | (joints >= upper - ON_BOUND_WITHIN_RAD)
    return [int(index) + 1 for index in np.flatnonzero(hit)]


def miss_mm(hand_position, wanted_position) -> tuple[float, float]:
    """How far the hand is from the place asked: sideways and up (+) or down (-), in mm."""
    difference = (np.asarray(hand_position, dtype=float) - np.asarray(wanted_position, dtype=float)) * 1000.0
    return float(np.hypot(difference[0], difference[1])), float(difference[2])


def turned_degrees(quaternion, wanted_quaternion) -> float:
    """The angle between two orientations (w, x, y, z; q and -q are the same orientation)."""
    one, other = (np.asarray(value, dtype=float) for value in (quaternion, wanted_quaternion))
    dot = abs(float(np.dot(one / np.linalg.norm(one), other / np.linalg.norm(other))))
    return math.degrees(2.0 * math.acos(min(1.0, dot)))


def is_off(sideways_mm: float, up_mm: float) -> bool:
    return sideways_mm >= OFF_FROM_MM or abs(up_mm) >= OFF_FROM_MM


def missed(row: dict) -> bool:
    return is_off(row["sideways"], row["up"]) or row["turned"] >= OFF_FROM_DEGREES


def reachable(rows_by_way: dict) -> list[bool]:
    """For every target: did at least one way of asking not miss it?"""
    return [not all(missed(row) for row in rows) for rows in zip(*rows_by_way.values())]


def summary(rows: list[dict], can_be_reached: list[bool]) -> str:
    """One line for one way of asking; rows hold sideways, up, turned, bound, questions."""
    off = [row for row in rows if missed(row)]
    avoidable = [row for row, can in zip(rows, can_be_reached) if can and missed(row)]
    line = (f"missed {len(off)} of {len(rows)} targets"
            f" | missed {len(avoidable)} of the {sum(can_be_reached)} reachable targets")
    if avoidable:
        sets = Counter("-".join(str(joint) for joint in row["bound"]) or "none" for row in avoidable)
        line += (" | joints on a bound in these: "
                 + ", ".join(f"{name}: {count}" for name, count in sorted(sets.items()))
                 + f" | largest: sideways {max(row['sideways'] for row in avoidable):.1f} mm,"
                 f" up or down {max(abs(row['up']) for row in avoidable):.1f} mm,"
                 f" turned {max(row['turned'] for row in avoidable):.1f} degrees")
    asked = sorted(row["questions"] for row in rows)
    return line + f" | questions per target: {asked[0]} to {asked[-1]}"


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--widest-turn", type=int, default=GRID_TURN_DEGREES[-1])
    args = parser.parse_args(argv[1:])
    if args.stride < 1:
        parser.error("--stride is 1 or more")
    if not 0 <= args.widest_turn <= GRID_TURN_DEGREES[-1]:
        parser.error(f"--widest-turn is 0 to {GRID_TURN_DEGREES[-1]}")

    started = time.monotonic()
    import inspect

    import jax.numpy as jnp
    import pyroki as pk
    from robot_descriptions.loaders.yourdfpy import load_robot_description

    import capx.integrations.franka.control as control
    import capx.serving.launch_pyroki_server as server
    from capx.integrations.franka.common import solve_ik_with_convergence

    home = np.concatenate([home_joints(inspect.getsource(control.FrankaControlApi.home_pose)), [FINGER_START_M]])
    postures = {"none": None, "home": home, "reset": reset_joints(home)}
    server.init_pyroki_server()
    released = server._ROBOT
    # The robot model built as init_pyroki_server builds it, with the library's
    # setting for the start of a search given.
    urdf = server.set_min_distance_from_limits(load_robot_description("panda_description"))
    robots = {"released": released,
              "start home": pk.Robot.from_urdf(urdf, default_joint_cfg=postures["home"]),
              "start reset": pk.Robot.from_urdf(urdf, default_joint_cfg=postures["reset"])}
    link_name = server._TARGET_LINK
    link = released.links.names.index(link_name)
    lower, upper = np.asarray(released.joints.lower_limits), np.asarray(released.joints.upper_limits)
    np.set_printoptions(precision=4, suppress=True)
    print(f"START link asked for: {link_name}")
    print(f"START home posture from CaP-X's home_pose: {postures['home'][:7]}")
    print(f"START reset posture (home, joint 7 half a turn back): {postures['reset'][:7]}")
    for name, robot in robots.items():
        print(f"START search start of the robot model '{name}': {np.asarray(robot.joint_var_cls.default_factory())}")
    print(f"START bounds: lower {lower[:7]} upper {upper[:7]}")
    print(f"START set-up took {time.monotonic() - started:.1f} s", flush=True)

    asked = {"count": 0}

    def solver(robot, search):
        def solve(target_pose_wxyz_xyz, prev_cfg=None):
            asked["count"] += 1
            wanted = np.asarray(target_pose_wxyz_xyz, dtype=np.float64)
            previous = None if prev_cfg is None else np.asarray(prev_cfg, dtype=np.float64)
            if search == "server":
                server._ROBOT = robot
                return np.array(server._do_solve_ik(wanted, previous))
            if search == "previous":
                return np.array(server.pks.solve_ik_vel_cost(
                    robot=robot, target_link_name=link_name, target_position=wanted[-3:],
                    target_wxyz=wanted[:-3], prev_cfg=previous, initial_cfg=previous))
            return np.array(server.pks.solve_ik_rest(
                robot=robot, target_link_name=link_name, target_position=wanted[-3:],
                target_wxyz=wanted[:-3], rest_cost_weights=jnp.array(0.0), initial_q=jnp.array(previous)))
        return solve

    def ask(way, wanted, last=None):
        """One target asked in one way; last is that way's answer for the
        target before (a chain), or None for the first question of a run."""
        _, model, first_previous, again, search = way
        asked["count"] = 0
        solve = solver(robots[model], search)
        previous = postures[first_previous] if last is None else last
        if again:
            answer = solve_ik_with_convergence(solve, wanted[:4], wanted[4:], previous, max_iters=QUESTIONS_AT_MOST)
        else:
            answer = solve(wanted, previous)
        pose = np.asarray(released.forward_kinematics(jnp.array(answer)))[link]
        sideways, up = miss_mm(pose[4:], wanted[4:])
        return {"sideways": sideways, "up": up, "turned": turned_degrees(pose[:4], wanted[:4]),
                "bound": on_bound(answer, lower, upper), "questions": asked["count"],
                "answer": np.asarray(answer)}

    for way in WAYS:
        first_started = time.monotonic()
        got = ask(way, trial_targets()[0])
        ask(way, trial_targets()[1], got["answer"])
        print(f"START first two questions, way {way[0]}: {time.monotonic() - first_started:.1f} s", flush=True)

    print("TRIAL the six targets of the trial of 6 December 2026, asked one after the other: sideways mm,"
          " up or down mm, turned degrees | joints on a bound | questions | answer")
    last = {way[0]: None for way in WAYS}
    for number, wanted in enumerate(trial_targets(), 1):
        for way in WAYS:
            got = ask(way, wanted, last[way[0]])
            last[way[0]] = got["answer"]
            print(f"TRIAL target {number} | {way[0]:{NAME_WIDTH}s} | {got['sideways']:5.1f} {got['up']:+6.1f} "
                  f"{got['turned']:5.1f} | {got['bound'] or '-'} | {got['questions']} | {got['answer'][:7]}",
                  flush=True)

    cells = grid_cells(args.stride, args.widest_turn)
    targets = grid_targets(args.stride, args.widest_turn)
    rows = {}
    for kind in ("first", "chain"):
        rows[kind] = {way[0]: [None] * len(targets) for way in WAYS}
        last = {way[0]: None for way in WAYS}
        pass_started = time.monotonic()
        order = chain_order(cells) if kind == "chain" else range(len(targets))
        for number, index in enumerate(order, 1):
            for way in WAYS:
                got = ask(way, targets[index], last[way[0]] if kind == "chain" else None)
                last[way[0]] = got["answer"]
                rows[kind][way[0]][index] = got
            if number % 100 == 0 or number == len(targets):
                elapsed = time.monotonic() - pass_started
                print(f"GRID {kind} target {number} of {len(targets)} | {elapsed:.1f} s | "
                      f"{elapsed / number:.3f} s per target", flush=True)
    can_be_reached = reachable({f"{kind} {name}": one for kind in rows for name, one in rows[kind].items()})
    print(f"RESULT grid: x {GRID_X[0]} to {GRID_X[-1]} m, y {GRID_Y[0]} to {GRID_Y[-1]} m, point height "
          f"{GRID_POINT_Z[0]} and {GRID_POINT_Z[1]} m, hand turned {-args.widest_turn} to "
          f"{args.widest_turn} degrees; every {args.stride}. target: {len(targets)} targets, "
          f"{sum(can_be_reached)} of them reached by at least one way of asking")
    turns = [cell[3] for cell in cells]
    distances = [cell[0] for cell in cells]
    for kind in rows:
        for way in WAYS:
            one = rows[kind][way[0]]
            print(f"RESULT {kind} | {way[0]:{NAME_WIDTH}s} | {summary(one, can_be_reached)}")
            print(f"RESULT {kind} | {way[0]:{NAME_WIDTH}s} | misses by hand turn in degrees: {misses_by(one, turns)}"
                  f" | by distance x in m: {misses_by(one, distances)}")
    unreached = Counter(f"{wanted[4]:.2f}" for wanted, can in zip(targets, can_be_reached) if not can)
    print("RESULT targets no way reached, by distance x in m: "
          + (", ".join(f"{x}: {count}" for x, count in sorted(unreached.items())) or "none"))
    print(f"RESULT whole check took {time.monotonic() - started:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
