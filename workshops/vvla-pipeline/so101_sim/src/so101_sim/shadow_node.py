# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# Portions of this file consist of AI-generated content. AI-assisted
# content has been reviewed and validated by the authors.

"""The twin beside the real arm, as a process: ``./run_pipeline.sh --with-twin``.

The trajectory controller publishes, every cycle, the positions it wrote to
the motors (``output``) and the positions it measured (``feedback``), under
one stamp. Each of those messages is one
:meth:`so101_sim.shadow.ShadowTwin.observe`: the twin advances by the time
between two stamps and takes the new command. The twin never commands the
arm, and after the first message it is never told where the arm is.

- ``/twin/joint_states``: the twin's joints, stamped like the message they
  answer.
- A window with the twin (``--viewer``).
- A recording of every cycle, written when the process is stopped, and the
  gap per joint printed with it. ``python -m so101_sim.fit`` reads it.

``so101_sim.stack serve`` starts this process for ``--with-twin``.
"""

from __future__ import annotations

import argparse
import contextlib
import logging
import math
import os
import threading
import time
from pathlib import Path

from so101_sim import MJCF_JOINTS, MOTOR_SHORT
from so101_sim.shadow import (
    ALL_JOINTS,
    ARM_JOINTS,
    GRIPPER_JOINT,
    Recorder,
    ShadowTwin,
    format_report,
    gap_report,
)

logger = logging.getLogger(__name__)

NODE_NAME = "twin_shadow"
TWIN_JOINT_STATES = "/twin/joint_states"
# Controller cycles between two lines of the running gap: 10 s at 50 Hz.
REPORT_EVERY = 500
_SHORT = {joint: MOTOR_SHORT[motor] for motor, joint in MJCF_JOINTS.items()}


class Shadow:
    """Feeds each controller state message to the twin, and records the cycle."""

    def __init__(self, node, twin: ShadowTwin, viewer=None):
        from control_msgs.msg import JointTrajectoryControllerState
        from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
        from sensor_msgs.msg import JointState

        from vla_pipeline.robot.moveit_arm import _controllers

        # MoveIt's controller table names the trajectory controller and its joints.
        controller = _controllers()["FollowJointTrajectory"]
        if set(controller.joints) != set(ARM_JOINTS):
            raise RuntimeError(
                f"the trajectory controller drives {sorted(controller.joints)}, the twin's arm joints are {sorted(ARM_JOINTS)}"
            )
        self.twin = twin
        self.recorder = Recorder(ALL_JOINTS)
        self.topic = f"/{controller.name}/controller_state"
        self._node = node
        self._viewer = viewer
        self._gripper: float | None = None
        self._waiting_logged = False
        self._JointState = JointState
        self._pub = node.create_publisher(JointState, TWIN_JOINT_STATES, 10)
        # Every cycle counts, so the subscription keeps a second of them if
        # this process is held up. Past that the oldest is dropped: the twin
        # then advances over the missing stamps under the last command it had.
        cycles = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=50)
        node.create_subscription(JointTrajectoryControllerState, self.topic, self._on_state, cycles)
        node.create_subscription(JointState, "/joint_states", self._on_joints, 10)

    def _on_joints(self, msg) -> None:
        """The real jaw. Its controller publishes no commanded position."""
        for name, position in zip(msg.name, msg.position):
            if name == GRIPPER_JOINT:
                self._gripper = float(position)

    def _on_state(self, msg) -> None:
        """One controller cycle.

        ``output`` is what the controller wrote to the motors in this cycle,
        read back from its command interfaces. ``reference`` is not that: the
        controller sends the trajectory's position one cycle ahead of the
        reference it publishes (``command_next_`` in
        joint_trajectory_controller.cpp), so a twin fed the reference runs
        20 ms behind an arm with the same motors.
        """
        names = list(msg.joint_names)
        if len(msg.feedback.positions) != len(names):
            return  # the controller has not read the arm yet
        if len(msg.output.positions) != len(names):
            raise RuntimeError(
                f"{self.topic} carries no 'output' positions: this trajectory controller does not "
                "publish what it writes to the motors, and the twin has nothing else to follow"
            )
        if self._gripper is None:
            if not self._waiting_logged:
                self._waiting_logged = True
                logger.info("The twin starts with the first /joint_states that carries %s.", GRIPPER_JOINT)
            return
        stamp = msg.header.stamp
        t = stamp.sec + stamp.nanosec * 1e-9
        command = dict(zip(names, msg.output.positions))
        measured = dict(zip(names, msg.feedback.positions))
        command[GRIPPER_JOINT] = measured[GRIPPER_JOINT] = self._gripper
        first = not self.twin.seated
        with self._viewer.lock() if self._viewer is not None else contextlib.nullcontext():
            sim = self.twin.observe(t, command, measured)
        self.recorder.add(t, command, measured, sim)
        out = self._JointState()
        out.header.stamp = stamp
        out.name = list(ALL_JOINTS)
        out.position = [sim[joint] for joint in ALL_JOINTS]
        self._pub.publish(out)
        if self._viewer is not None and self._viewer.is_running():
            self._viewer.sync()
        if first:
            logger.info("The twin is at the arm's pose and follows %s from here.", self.topic)
        if len(self.recorder) % REPORT_EVERY == 0:
            recording = self.recorder.recording()
            report = gap_report(recording.part(len(recording) - REPORT_EVERY, len(recording)), lags=False)
            logger.info(
                "Gap between arm and twin over the last %d cycles, degrees rms: %s",
                REPORT_EVERY,
                "  ".join(f"{_SHORT[joint]} {math.degrees(row['gap_rms']):.2f}" for joint, row in report.items()),
            )


def _window_with_a_title_bar() -> None:
    """Choose GLFW's X11 library where an X display exists. Call before MuJoCo is imported.

    On a Wayland desktop GLFW's Wayland library finds no decoration plugin
    here and draws the window without a title bar, so it cannot be moved. The
    X11 library, through XWayland, draws one. ``import mujoco`` loads GLFW, so
    this has to run first. A value already set stays.
    """
    if os.environ.get("DISPLAY"):
        os.environ.setdefault("PYGLFW_LIBRARY_VARIANT", "x11")


def _open_viewer(twin: ShadowTwin):
    """MuJoCo's window on the twin's model, and the threads that draw it.

    The window reads the state this process steps.
    """
    import mujoco.viewer

    before = set(threading.enumerate())
    viewer = mujoco.viewer.launch_passive(twin.model, twin.data, show_left_ui=False, show_right_ui=False)
    threads = [thread for thread in threading.enumerate() if thread not in before]
    with viewer.lock():
        viewer.cam.lookat[:] = (0.17, 0.0, 0.18)
        viewer.cam.distance = 0.9
        viewer.cam.azimuth = 150.0
        viewer.cam.elevation = -24.0
    viewer.sync()
    return viewer, threads


def _close_viewer(viewer, threads) -> None:
    """Close the window and let its threads finish.

    MuJoCo draws from a daemon thread, which destroys the window after
    ``close``. A process that exits before that thread is done runs GLFW's
    exit handler under it and dies with a segmentation fault in libEGL
    (measured 2026-11-30, on Wayland).
    """
    viewer.close()
    for thread in threads:
        thread.join()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="The MuJoCo twin beside the real arm")
    parser.add_argument("--config", default=None)
    parser.add_argument("--viewer", action="store_true", help="show the twin in a MuJoCo window")
    parser.add_argument("--record", default=None, help="where the recording goes (default: sim.shadow.record_dir)")
    args = parser.parse_args()

    import rclpy
    from rclpy.executors import SingleThreadedExecutor

    from so101_sim.config import load_sim_config
    from so101_sim.spin import spin_until_shutdown
    from vla_pipeline.utils.config import REPO_ROOT, load_config

    settings = load_sim_config(load_config(args.config))["shadow"]
    params, delay_s = None, 0.0
    if settings["params"]:
        from so101_sim.fit import load_proposal

        proposal = Path(settings["params"])
        proposal = proposal if proposal.is_absolute() else REPO_ROOT / proposal
        params, delay_s = load_proposal(proposal)
        logger.info("The twin's motors are %s (command delay %.0f ms).", proposal, delay_s * 1000.0)
    else:
        logger.info("The twin's motors are the model's (so101.xml).")
    record = Path(args.record) if args.record else (
        REPO_ROOT / settings["record_dir"] / time.strftime("shadow-%Y%m%d-%H%M%S.npz")
    )

    if args.viewer:
        _window_with_a_title_bar()
    twin = ShadowTwin(params=params, delay_s=delay_s)
    viewer, viewer_threads = _open_viewer(twin) if args.viewer else (None, [])
    rclpy.init()
    node = rclpy.create_node(NODE_NAME)
    shadow = Shadow(node, twin, viewer)
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    logger.info("Recording to %s when this process is stopped.", record)
    try:
        spin_until_shutdown(executor)
    finally:
        if viewer is not None:
            _close_viewer(viewer, viewer_threads)
        if len(shadow.recorder):
            recording = shadow.recorder.recording()
            recording.save(record)
            print(f"\nThe arm and its twin, {len(recording)} controller cycles "
                  f"({recording.t[-1] - recording.t[0]:.1f} s), recorded in {record}", flush=True)
            print(format_report(gap_report(recording)), flush=True)
            print(f"Fit the twin's motors to it: python -m so101_sim.fit {record}", flush=True)
        else:
            print(f"No message arrived on {shadow.topic}: nothing was recorded.", flush=True)


if __name__ == "__main__":
    main()
