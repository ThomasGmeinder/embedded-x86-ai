"""Where is the gripper of the stacking scene for which joint angles? Step 0 of GAP_PLAN.md.

Run with .venv-sapien, PYTHONPATH = <workshop>/src : <workshop>/third_party/Xbotics-SO101-Sim,
from the workshop folder:
    arm_poses_from_the_scene.py <folder of a finished stack2-recording-rig test> <output folder> [<steps>]

With <steps> only that many of the test's steps are replayed (a trial).

No model is run. A finished test is played again from its stored commands, as
replay_landings_with_contacts.py does: the environment is built as the test
worker builds it, started from the test's environment seed, given the same
stacking goal, and stepped with the stored command of every step. After every
step the two cubes must be where the test stored them; the largest difference
is reported.

After every step the simulator is read: the joint angles, where the links
LINKS are and how they are turned, and the scene's gripper tip (the midpoint
of the two fingertips). Two things are done with these readings:

1. The simulator's own arm model (SAPIEN's create_pinocchio_model) is given
   the same joint angles; the place and the turn it has every link at are
   compared with the simulator's.
2. They are written to <output folder>/arm-poses.npz, with the facts of the
   scene in arm-poses.json, for lerobot_ik_on_the_twin.py, which runs in
   another Python environment.

Refuses to overwrite its two files.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

import so101_smolvla.sapien_stack_env  # noqa: F401  (registers the stacking tasks)
from so101_smolvla.reachable_workspace import REACHABLE_CENTER, REACHABLE_HALF_EXTENT
from so101_smolvla.sapien_config import environment_arguments
from so101_smolvla.sapien_env_worker import _new_environment
from so101_smolvla.stack_recording_rig import ARM_JOINTS

TASK = "stack2-recording-rig"
SOURCE, TARGET = "red", "blue"
# gripper_frame_link is the frame LeRobot's kinematics aims at by default.
LINKS = ("gripper_frame_link", "gripper_link", "finger1_tip", "finger2_tip")
REPEATS_MM = 0.5
PROGRESS_EVERY = 100


def numbers(value) -> np.ndarray:
    return value[0].detach().cpu().numpy().astype(np.float64)


def turn_deg(one: np.ndarray, other: np.ndarray) -> float:
    """The angle of the one turn that takes one orientation to the other."""
    trace = np.trace(one[:3, :3].T @ other[:3, :3])
    return float(np.degrees(np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0))))


def main(test_folder: str, output_folder: str, steps: str | None = None) -> None:
    test, output = Path(test_folder), Path(output_folder)
    poses_file, facts_file = output / "arm-poses.npz", output / "arm-poses.json"
    for file in (poses_file, facts_file):
        if file.exists():
            raise SystemExit(f"{file} exists; choose another output folder")
    result = json.loads((test / "result.json").read_text())
    if result["task_mode"] != TASK:
        raise SystemExit(f"{test} is a test of {result['task_mode']}, not of {TASK}")
    stored = np.load(test / "trajectory.npz")
    commands = stored["commanded"] if steps is None else stored["commanded"][: int(steps)]
    stored_cubes = {colour: stored[f"cube_position_{colour}"] for colour in (SOURCE, TARGET)}

    env = _new_environment(environment_arguments(TASK), int(result["steps_per_command"]) + 10)
    readings: dict[str, list[np.ndarray]] = {
        "joints_rad": [], "tip": [],
        **{name: [] for name in LINKS},
        **{f"model_{name}": [] for name in LINKS},
    }
    differs_mm = 0.0
    started = time.monotonic()
    try:
        env.reset(seed=int(result["environment_seed"]))
        inner = env._env.unwrapped
        inner.set_stack_goal(SOURCE, TARGET)
        robot = inner.agent.robot
        joints = [joint.name for joint in robot.active_joints]
        if tuple(joints[: len(ARM_JOINTS)]) != ARM_JOINTS:
            raise SystemExit(f"the arm joints are {joints}, expected {ARM_JOINTS} first")
        base = numbers(robot.pose.to_transformation_matrix())
        if not np.allclose(base, np.eye(4), atol=1e-9):
            raise SystemExit(f"the robot base is not at the origin of the scene:\n{base}")
        model = robot.create_pinocchio_model()
        # The arm model numbers its links as the simulator lists them, and robot.links is that
        # list with the names the scene uses (the simulator's own names carry a prefix).
        order = [link.name for link in robot.links]
        missing = [name for name in LINKS if name not in order]
        if missing:
            raise SystemExit(f"the robot has no links {missing}; it has {order}")
        links = {name: robot.links_map[name] for name in LINKS}
        cubes_at_start = {
            colour: numbers(cube.pose.p).tolist() for colour, cube in inner.cubes.items()
        }
        for step, command in enumerate(commands):
            env.step(command.astype(np.float32))
            for colour, places in stored_cubes.items():
                place = numbers(inner.cubes[colour].pose.p)
                differs_mm = max(differs_mm, float(1000.0 * np.abs(place - places[step]).max()))
            angles = numbers(robot.get_qpos())
            model.compute_forward_kinematics(angles)
            readings["joints_rad"].append(angles)
            readings["tip"].append(numbers(inner.agent.tcp_pos))
            for name in LINKS:
                readings[name].append(numbers(links[name].pose.to_transformation_matrix()))
                readings[f"model_{name}"].append(
                    np.asarray(model.get_link_pose(order.index(name)).to_transformation_matrix(),
                               dtype=np.float64))
            if (step + 1) % PROGRESS_EVERY == 0 or step + 1 == len(commands):
                print(f"step {step + 1} of {len(commands)}, cubes within {differs_mm:.3f} mm "
                      "of the stored test", flush=True)
        limits = numbers(robot.get_qlimits())
        table_height = float(inner.TABLE_SURFACE_Z)
        cube_sizes = {colour: float(size) for colour, size in inner.cube_sizes.items()}
        urdf = str(inner.agent.urdf_path)
    finally:
        env.close()

    arrays = {name: np.stack(rows) for name, rows in readings.items()}
    model_against_scene = {
        name: {
            "largest_place_difference_mm": float(1000.0 * np.linalg.norm(
                arrays[name][:, :3, 3] - arrays[f"model_{name}"][:, :3, 3], axis=1).max()),
            "largest_turn_difference_deg": max(
                turn_deg(scene, modelled)
                for scene, modelled in zip(arrays[name], arrays[f"model_{name}"])),
        }
        for name in LINKS
    }
    midpoint = (arrays["finger1_tip"][:, :3, 3] + arrays["finger2_tip"][:, :3, 3]) / 2.0
    frame_to_tip = 1000.0 * np.linalg.norm(arrays["gripper_frame_link"][:, :3, 3] - arrays["tip"], axis=1)
    facts = {
        "task": TASK,
        "test": str(test),
        "environment_seed": int(result["environment_seed"]),
        "test_stacked": bool(result["success"]),
        "steps": int(len(commands)),
        "seconds": round(time.monotonic() - started, 1),
        "replay_differs_from_the_test_by_mm": round(differs_mm, 3),
        "replay_repeats_the_test": differs_mm <= REPEATS_MM,
        "simulator_arm_model_against_the_scene": model_against_scene,
        "scene_tip_against_fingertip_midpoint_mm": float(
            1000.0 * np.linalg.norm(arrays["tip"] - midpoint, axis=1).max()),
        "gripper_frame_link_to_scene_tip_mm": {
            "smallest": float(frame_to_tip.min()), "largest": float(frame_to_tip.max())},
        "urdf": urdf,
        "arm_joints": list(ARM_JOINTS),
        "joints": joints,
        "joint_limits_rad": limits.tolist(),
        "table_height_m": table_height,
        "cube_sizes_m": cube_sizes,
        "cube_places_at_start_m": cubes_at_start,
        "reachable_square_m": {
            "centre": np.asarray(REACHABLE_CENTER, dtype=np.float64).tolist(),
            "half_extent": np.asarray(REACHABLE_HALF_EXTENT, dtype=np.float64).tolist(),
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    np.savez(poses_file, **arrays)
    facts_file.write_text(json.dumps(facts, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({key: facts[key] for key in (
        "steps", "seconds", "replay_differs_from_the_test_by_mm", "replay_repeats_the_test",
        "simulator_arm_model_against_the_scene", "scene_tip_against_fingertip_midpoint_mm",
        "gripper_frame_link_to_scene_tip_mm", "table_height_m", "cube_sizes_m")}, indent=1),
        flush=True)
    print(f"wrote {poses_file} and {facts_file}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
