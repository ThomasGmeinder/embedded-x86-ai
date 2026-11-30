# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# Portions of this file consist of AI-generated content. AI-assisted
# content has been reviewed and validated by the authors.

"""The twin beside the real arm: the same commands, its own physics, and the gap.

``./run_pipeline.sh --with-twin`` runs the real SO-101 and, beside it, the
MuJoCo model of the arm that ``--digital-twin`` uses (:func:`load_model`). It
receives every position the trajectory controller writes to the motors. The
twin is never told where the real arm is after the first message: it answers
the command with its own motor model. The difference between the real joint
and the twin's joint is the sim-to-real gap of that motor model, per joint.

:class:`ShadowTwin` is the one place that turns a command into the twin's
motion. The live process (:mod:`so101_sim.shadow_node`), the replay of a
recording (:func:`replay`) and the fit of the motor parameters
(:mod:`so101_sim.fit`) all call :meth:`ShadowTwin.observe`, so a recording
replayed with the parameters it was made with gives the recorded twin back.

This module does not import ROS.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np

from so101_sim import MJCF_JOINTS

GRIPPER_JOINT = MJCF_JOINTS["gripper"]
# The trajectory controller's joints. Its state message carries the commanded
# and the measured position of each, so the gap is measured on these five.
ARM_JOINTS = tuple(joint for motor, joint in MJCF_JOINTS.items() if motor != "gripper")
# The gripper has its own controller, which publishes no commanded position.
# The twin's jaw is sent the real jaw's measured position: it follows, and it
# is left out of the gap.
ALL_JOINTS = (*ARM_JOINTS, GRIPPER_JOINT)

# The motor parameters of one joint. ``forcelimit`` is the actuator's
# ``forcerange``, the same in both directions: the model's motor is at that
# limit (1.91 N·m) from 0.11 degrees of position error on, so during a move it
# is the limit, more than ``kp``, that sets how fast the joint follows.
# ``kv`` of the position actuator is not listed: it and the joint ``damping``
# are both a torque proportional to joint speed, so only their sum shows in a
# motion. ``damping`` carries a change.
MOTOR_PARAMS = ("kp", "forcelimit", "damping", "frictionloss", "armature")
# A joint whose command moved less than this in a recording says nothing about
# its motor: no lag is reported for it and its parameters are not fitted.
MOVED_RAD = 0.1
# A lag is reported to this resolution.
LAG_STEP_S = 0.001


def load_model():
    """The twin's arm on its table: the scene ``--digital-twin`` loads, without the loose objects.

    The scene is the config's ``sim.scene``. It is the arm of ``so101.xml``
    plus what the twin needs around it: the table, and the collision pair the
    folded rest pose must not count (the arm alone stops the elbow 0.7 degrees
    short of that pose). The ball, bottle, book and toothbrush are taken out:
    the twin beside the real arm does not know where the real ones are, so
    they would be obstacles in the wrong place.
    """
    import mujoco

    from so101_sim.assets import require
    from so101_sim.config import load_sim_config, scene_path
    from vla_pipeline.utils.config import load_config

    require()
    spec = mujoco.MjSpec.from_file(str(scene_path(load_sim_config(load_config()))))
    loose = [
        body for body in spec.bodies
        if any(joint.type == mujoco.mjtJoint.mjJNT_FREE for joint in body.joints)
    ]
    for body in loose:
        spec.delete(body)
    return spec.compile()


def _ids(model, joint: str) -> tuple[int, int, int]:
    """``(qpos address, dof address, actuator id)`` of ``joint``."""
    import mujoco

    joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint)
    actuator = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, joint)
    if joint_id < 0 or actuator < 0:
        raise KeyError(f"the twin's model has no joint and actuator named {joint!r}")
    return int(model.jnt_qposadr[joint_id]), int(model.jnt_dofadr[joint_id]), int(actuator)


def motor_params(model, joints=ALL_JOINTS) -> dict[str, dict[str, float]]:
    """``{joint: {parameter: value}}`` for :data:`MOTOR_PARAMS`, as ``model`` has them."""
    out = {}
    for joint in joints:
        _qpos, dof, actuator = _ids(model, joint)
        out[joint] = {
            "kp": float(model.actuator_gainprm[actuator, 0]),
            "forcelimit": float(model.actuator_forcerange[actuator, 1]),
            "damping": float(model.dof_damping[dof]),
            "frictionloss": float(model.dof_frictionloss[dof]),
            "armature": float(model.dof_armature[dof]),
        }
    return out


def apply_params(model, params: Mapping[str, Mapping[str, float]]) -> None:
    """Write ``{joint: {parameter: value}}`` into ``model``.

    A position actuator's torque is ``kp * (command - position) - kv * speed``:
    ``kp`` is both the gain on the command and the bias on the position.
    """
    import mujoco

    for joint, values in params.items():
        _qpos, dof, actuator = _ids(model, joint)
        for name, value in values.items():
            value = float(value)
            if name == "kp":
                model.actuator_gainprm[actuator, 0] = value
                model.actuator_biasprm[actuator, 1] = -value
            elif name == "forcelimit":
                model.actuator_forcerange[actuator] = (-value, value)
            elif name == "damping":
                model.dof_damping[dof] = value
            elif name == "frictionloss":
                model.dof_frictionloss[dof] = value
            elif name == "armature":
                model.dof_armature[dof] = value
            else:
                raise KeyError(f"{name!r} is not a motor parameter: {MOTOR_PARAMS}")
    # The solver scales the friction constraint with each joint's inertia.
    mujoco.mj_setConst(model, mujoco.MjData(model))


class ShadowTwin:
    """The arm model, driven by the positions the real controller commands.

    ``delay_s`` is the time between the controller issuing a command and the
    motor acting on it. A command issued at ``t`` reaches the twin's motors at
    ``t + delay_s``.
    """

    def __init__(self, model=None, params: Mapping | None = None, delay_s: float = 0.0):
        import mujoco

        self.model = load_model() if model is None else model
        if params:
            apply_params(self.model, params)
        self.data = mujoco.MjData(self.model)
        self.delay_s = float(delay_s)
        self._ids = {joint: _ids(self.model, joint) for joint in ALL_JOINTS}
        self._time: float | None = None  # the controller's clock at the twin's state
        self._pending: deque[tuple[float, dict[str, float]]] = deque()

    @property
    def seated(self) -> bool:
        return self._time is not None

    def positions(self) -> dict[str, float]:
        """Every joint of the twin, in radians."""
        return {joint: float(self.data.qpos[ids[0]]) for joint, ids in self._ids.items()}

    def _apply(self, command: Mapping[str, float]) -> None:
        for joint, value in command.items():
            self.data.ctrl[self._ids[joint][2]] = float(value)

    def _seat(self, t: float, measured: Mapping[str, float]) -> None:
        """Put the twin where the real arm is, at rest, holding that pose."""
        import mujoco

        mujoco.mj_resetData(self.model, self.data)
        for joint, value in measured.items():
            self.data.qpos[self._ids[joint][0]] = float(value)
        self._apply(measured)
        mujoco.mj_forward(self.model, self.data)
        self._time = t
        self._pending.clear()

    def _step_to(self, t: float) -> None:
        """Whole physics steps up to ``t``. The remainder carries to the next call."""
        import mujoco

        steps = math.floor((t - self._time) / self.model.opt.timestep + 0.5)
        if steps > 0:
            mujoco.mj_step(self.model, self.data, steps)
            self._time += steps * self.model.opt.timestep

    def observe(self, t: float, command: Mapping[str, float], measured: Mapping[str, float]) -> dict[str, float]:
        """One controller cycle: where the twin is at ``t``, then take ``command``.

        ``t`` is the controller's stamp, ``command`` the positions it commands
        from ``t`` on, and ``measured`` the real joints it read at ``t``. The
        twin advances from the previous stamp to ``t`` under the commands it
        already had. Its joints at ``t`` are returned, to compare with
        ``measured``. ``measured`` moves the twin only on the first call, and
        after the controller's clock ran backwards (a restarted controller).
        """
        if self._time is None or t < self._time:
            self._seat(t, measured)
        else:
            while self._pending and self._pending[0][0] <= t:
                due, held = self._pending.popleft()
                self._step_to(due)
                self._apply(held)
            self._step_to(t)
        seen = self.positions()
        if self.delay_s > 0.0:
            self._pending.append((t + self.delay_s, dict(command)))
        else:
            self._apply(command)
        return seen


@dataclass
class Recording:
    """One session: per controller cycle, the command, the real arm and the twin.

    ``command``, ``real`` and ``sim`` are ``(cycles, joints)`` in radians and
    ``t`` is the controller's stamp of each cycle in seconds.
    """

    joints: tuple[str, ...]
    t: np.ndarray
    command: np.ndarray
    real: np.ndarray
    sim: np.ndarray

    def __len__(self) -> int:
        return len(self.t)

    def column(self, joint: str) -> int:
        return self.joints.index(joint)

    def part(self, start: int, stop: int) -> "Recording":
        """Cycles ``start`` to ``stop``, as a recording of its own."""
        return Recording(
            self.joints, self.t[start:stop], self.command[start:stop],
            self.real[start:stop], self.sim[start:stop],
        )

    def save(self, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as handle:
            np.savez(
                handle, joints=np.array(self.joints), t=self.t,
                command=self.command, real=self.real, sim=self.sim,
            )
        return path

    @classmethod
    def load(cls, path) -> "Recording":
        with np.load(Path(path)) as data:
            return cls(
                tuple(str(name) for name in data["joints"]),
                np.array(data["t"], float), np.array(data["command"], float),
                np.array(data["real"], float), np.array(data["sim"], float),
            )


class Recorder:
    """Collects the cycles of a live session into a :class:`Recording`."""

    def __init__(self, joints=ALL_JOINTS):
        self.joints = tuple(joints)
        self._rows: list[tuple[float, list[float], list[float], list[float]]] = []

    def __len__(self) -> int:
        return len(self._rows)

    def add(self, t: float, command: Mapping[str, float], real: Mapping[str, float], sim: Mapping[str, float]) -> None:
        self._rows.append((
            float(t),
            [float(command[joint]) for joint in self.joints],
            [float(real[joint]) for joint in self.joints],
            [float(sim[joint]) for joint in self.joints],
        ))

    def recording(self) -> Recording:
        width = len(self.joints)
        return Recording(
            self.joints,
            np.array([row[0] for row in self._rows], float),
            np.array([row[1] for row in self._rows], float).reshape(-1, width),
            np.array([row[2] for row in self._rows], float).reshape(-1, width),
            np.array([row[3] for row in self._rows], float).reshape(-1, width),
        )


def replay(recording: Recording, model=None, params: Mapping | None = None, delay_s: float = 0.0) -> np.ndarray:
    """The twin's joints for the commands of ``recording``: ``(cycles, joints)``.

    The same calls the live process made, so with the model, parameters and
    delay of the session this is ``recording.sim``. ``model`` is changed when
    ``params`` are given.
    """
    twin = ShadowTwin(model, params, delay_s)
    out = np.empty_like(recording.command)
    for row in range(len(recording)):
        command = dict(zip(recording.joints, recording.command[row]))
        measured = dict(zip(recording.joints, recording.real[row]))
        seen = twin.observe(float(recording.t[row]), command, measured)
        out[row] = [seen[joint] for joint in recording.joints]
    return out


def lag_s(t: np.ndarray, command: np.ndarray, response: np.ndarray, limit_s: float = 0.5) -> float | None:
    """How long ``response`` runs behind ``command``, in seconds.

    The command is shifted in time, a millisecond at a time up to ``limit_s``
    either way, and the shift whose speed correlates best with the response's
    speed is the lag. Speeds, not positions, so a constant offset between the
    two does not count. Every shift is judged on the same stretch of the
    session, ``limit_s`` in from both ends: a window that shrank with the shift
    would favour small shifts. ``None`` when the command moved less than
    :data:`MOVED_RAD`, or the session is not longer than both margins.
    """
    if float(np.ptp(command)) < MOVED_RAD:
        return None
    period = float(np.median(np.diff(t)))
    inner = np.arange(t[0] + limit_s, t[-1] - limit_s, period)
    if len(inner) < 8:
        return None
    speed = np.diff(np.interp(inner, t, response))
    speed = speed - speed.mean()
    shifts = np.arange(-limit_s, limit_s + LAG_STEP_S / 2.0, LAG_STEP_S)
    scores = []
    for shift in shifts:
        shifted = np.diff(np.interp(inner - shift, t, command))
        shifted = shifted - shifted.mean()
        norm = float(np.linalg.norm(shifted)) * float(np.linalg.norm(speed))
        scores.append(float(np.dot(shifted, speed)) / norm if norm > 0.0 else -1.0)
    return float(shifts[int(np.argmax(scores))])


def _rms(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(values)))) if len(values) else float("nan")


def gap_report(
    recording: Recording, sim: np.ndarray | None = None, joints=ARM_JOINTS, lags: bool = True,
) -> dict[str, dict]:
    """Per joint: the gap between the real arm and the twin, and each one's lag.

    - ``gap_rms`` / ``gap_max``: real joint minus twin joint over the session, radians.
    - ``real_error_rms`` / ``sim_error_rms``: how far each is from the command.
    - ``real_lag_s`` / ``sim_lag_s``: how long each runs behind the command.
    - ``travel``: how far the command moved. Below :data:`MOVED_RAD` the lags are ``None``.

    ``sim`` replaces the recorded twin, to judge other motor parameters on the
    same session. ``lags=False`` leaves both lags ``None``.
    """
    twin = recording.sim if sim is None else sim
    report = {}
    for joint in joints:
        col = recording.column(joint)
        command, real, model = recording.command[:, col], recording.real[:, col], twin[:, col]
        report[joint] = {
            "travel": float(np.ptp(command)) if len(command) else 0.0,
            "gap_rms": _rms(real - model),
            "gap_max": float(np.max(np.abs(real - model))) if len(real) else float("nan"),
            "real_error_rms": _rms(real - command),
            "sim_error_rms": _rms(model - command),
            "real_lag_s": lag_s(recording.t, command, real) if lags else None,
            "sim_lag_s": lag_s(recording.t, command, model) if lags else None,
        }
    return report


def format_report(report: Mapping[str, Mapping]) -> str:
    """The gap report as the table the live process and the fit print."""

    def ms(value) -> str:
        return "    -" if value is None else f"{value * 1000.0:5.0f}"

    lines = [
        "joint                 travel   gap rms   gap max   real lag   twin lag",
        "                       (deg)     (deg)     (deg)       (ms)       (ms)",
    ]
    for joint, row in report.items():
        lines.append(
            f"{joint:<20} {math.degrees(row['travel']):7.1f} {math.degrees(row['gap_rms']):9.2f} "
            f"{math.degrees(row['gap_max']):9.2f}      {ms(row['real_lag_s'])}      {ms(row['sim_lag_s'])}"
        )
    return "\n".join(lines)
