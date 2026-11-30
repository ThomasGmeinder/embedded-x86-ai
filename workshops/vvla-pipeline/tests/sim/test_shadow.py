# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# Portions of this file consist of AI-generated content. AI-assisted
# content has been reviewed and validated by the authors.

"""The twin beside the arm (``--with-twin``): its physics, the gap, and the fit.

No real SO-101 is attached to the machine these tests run on. The arm here is
a stand-in: the same MuJoCo model with other motors and a command delay,
driven by the same commands. That is an arm whose gap to the twin is known,
which a real arm's is not. ``tests/moveit/test_shadow_node.py`` runs the
process against the trajectory controller of the ros2_control twin.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from so101_sim.shadow import (
    ALL_JOINTS,
    ARM_JOINTS,
    GRIPPER_JOINT,
    Recording,
    ShadowTwin,
    apply_params,
    gap_report,
    lag_s,
    load_model,
    motor_params,
    replay,
)

pytestmark = pytest.mark.sim

PAN, LIFT, ELBOW = "shoulder_pan_joint", "shoulder_lift_joint", "elbow_flex_joint"
PERIOD_S = 0.02  # the trajectory controller's cycle
JAW_RAD = 0.03
# A weaker, more damped pan motor and a slower elbow, behind a 20 ms delay.
ARM_MOTORS = {
    PAN: {"kp": 600.0, "forcelimit": 1.3, "damping": 1.1, "frictionloss": 0.11, "armature": 0.045},
    ELBOW: {"kp": 800.0, "forcelimit": 1.6, "damping": 0.75, "frictionloss": 0.052, "armature": 0.035},
}
ARM_DELAY_S = 0.02


def _commands(seed: int, seconds: float, joints=(PAN, ELBOW)) -> tuple[np.ndarray, np.ndarray]:
    """Stamps and commanded positions: each of ``joints`` on three sine waves, from rest."""
    rng = np.random.default_rng(seed)
    t = np.arange(0.0, seconds, PERIOD_S)
    command = np.zeros((len(t), len(ALL_JOINTS)))
    ease = np.minimum(t, 1.0)
    for joint in joints:
        wave = sum(
            rng.uniform(0.1, 0.3) * np.sin(2.0 * math.pi * rng.uniform(0.2, 1.6) * t + rng.uniform(0.0, 6.28))
            for _ in range(3)
        )
        command[:, ALL_JOINTS.index(joint)] = wave * ease
    command[:, ALL_JOINTS.index(GRIPPER_JOINT)] = JAW_RAD
    return t, command


def _session(seed: int, seconds: float, motors=None, delay_s: float = 0.0, joints=(PAN, ELBOW)) -> Recording:
    """What ``--with-twin`` records beside an arm with ``motors`` behind ``delay_s``."""
    t, command = _commands(seed, seconds, joints)
    rest = np.zeros_like(command)
    rest[:, ALL_JOINTS.index(GRIPPER_JOINT)] = JAW_RAD
    arm = replay(Recording(ALL_JOINTS, t, command, rest, rest), load_model(), motors, delay_s)
    recording = Recording(ALL_JOINTS, t, command, arm, np.zeros_like(command))
    recording.sim[:] = replay(recording)
    return recording


def test_an_arm_with_the_twins_motors_shows_no_gap():
    report = gap_report(_session(1, 6.0))
    for joint in (PAN, ELBOW):
        assert report[joint]["travel"] > 0.3
        assert report[joint]["gap_max"] == 0.0, report[joint]


def test_other_motors_in_the_arm_show_as_a_gap_on_those_joints():
    report = gap_report(_session(1, 8.0, ARM_MOTORS, ARM_DELAY_S))
    for joint in (PAN, ELBOW):
        assert math.degrees(report[joint]["gap_rms"]) > 1.0, report[joint]
        # The arm runs further behind its command than the twin does.
        assert report[joint]["real_lag_s"] > report[joint]["sim_lag_s"] + ARM_DELAY_S, report[joint]
    # The lift was commanded to hold, with the model's motor, so it is not part of the gap.
    assert report[LIFT]["real_lag_s"] is None
    assert math.degrees(report[LIFT]["gap_rms"]) < 0.5, report[LIFT]


def test_the_lag_of_a_shifted_copy_is_the_shift():
    t = np.arange(0.0, 10.0, PERIOD_S)

    def wave(at):
        return 0.4 * np.sin(2.0 * math.pi * 0.5 * at) + 0.2 * np.sin(2.0 * math.pi * 1.3 * at)

    assert lag_s(t, wave(t), wave(t - 0.045)) == pytest.approx(0.045, abs=0.003)
    assert lag_s(t, wave(t), wave(t)) == pytest.approx(0.0, abs=0.003)
    # A constant offset between the two is not a lag.
    assert lag_s(t, wave(t), wave(t - 0.045) + 0.3) == pytest.approx(0.045, abs=0.003)
    assert lag_s(t, np.full_like(t, 0.2), wave(t)) is None


def test_the_twin_takes_the_arms_pose_once_and_then_only_commands():
    twin = ShadowTwin()
    hold = {joint: 0.0 for joint in ALL_JOINTS} | {GRIPPER_JOINT: JAW_RAD}
    start = hold | {PAN: 0.5}
    assert twin.observe(10.0, start, start)[PAN] == pytest.approx(0.5)
    # The arm is reported far away. The twin stays with its command.
    elsewhere = hold | {PAN: -1.0}
    for cycle in range(1, 50):
        seen = twin.observe(10.0 + cycle * PERIOD_S, start, elsewhere)
    assert seen[PAN] == pytest.approx(0.5, abs=0.01)
    # The controller's clock went back: a restarted controller. The twin is seated again.
    assert twin.observe(3.0, elsewhere, elsewhere)[PAN] == pytest.approx(-1.0)


def test_a_delayed_command_reaches_the_twins_motor_late():
    hold = {joint: 0.0 for joint in ALL_JOINTS} | {GRIPPER_JOINT: JAW_RAD}
    move = hold | {PAN: 0.4}

    def first_cycle_that_moved(delay_s: float) -> int:
        twin = ShadowTwin(delay_s=delay_s)
        twin.observe(0.0, hold, hold)
        twin.observe(PERIOD_S, move, hold)
        for cycle in range(2, 12):
            if abs(twin.observe(cycle * PERIOD_S, move, hold)[PAN]) > 1e-4:
                return cycle
        raise AssertionError("the twin never moved")

    assert first_cycle_that_moved(0.0) == 2
    assert first_cycle_that_moved(2 * PERIOD_S) == 4


def test_a_recording_survives_the_file_and_replays_to_the_recorded_twin(tmp_path):
    recording = _session(3, 4.0, ARM_MOTORS, ARM_DELAY_S)
    loaded = Recording.load(recording.save(tmp_path / "logs" / "session.npz"))
    assert loaded.joints == ALL_JOINTS
    for name in ("t", "command", "real", "sim"):
        assert np.array_equal(getattr(loaded, name), getattr(recording, name)), name
    assert np.array_equal(replay(loaded), recording.sim)


def test_motor_parameters_read_back_as_written():
    model = load_model()
    apply_params(model, {PAN: ARM_MOTORS[PAN]})
    assert motor_params(model, [PAN])[PAN] == pytest.approx(ARM_MOTORS[PAN])
    assert motor_params(model, [LIFT]) == motor_params(load_model(), [LIFT])
    with pytest.raises(KeyError):
        apply_params(model, {PAN: {"stiffness": 1.0}})
    with pytest.raises(KeyError):
        apply_params(model, {"shoulder": {"kp": 1.0}})


@pytest.mark.timeout(300)
def test_the_fit_closes_the_gap_on_motion_it_was_not_fitted_to(tmp_path):
    """``python -m so101_sim.fit`` as it is typed, on two sessions beside the stand-in arm."""
    import json
    import subprocess
    import sys

    from so101_sim.fit import load_proposal

    fitted_on = _session(1, 12.0, ARM_MOTORS, ARM_DELAY_S).save(tmp_path / "a.npz")
    held_out = _session(2, 8.0, ARM_MOTORS, ARM_DELAY_S)
    judged_on = held_out.save(tmp_path / "b.npz")
    out = tmp_path / "a.fit.json"
    run = subprocess.run(
        [sys.executable, "-m", "so101_sim.fit", str(fitted_on), "--validate", str(judged_on)],
        capture_output=True, text=True, timeout=280,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    assert "reduces the gap on motion it was not fitted to" in run.stdout, run.stdout
    print(run.stdout)

    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["reduces_the_gap_on_held_out_motion"] is True
    assert set(doc["joints"]) == {PAN, ELBOW}
    assert set(doc["not_fitted"]) == set(ARM_JOINTS) - {PAN, ELBOW}
    # The stand-in arm's delay is on the fit's grid of delays.
    assert doc["delay_s"] == pytest.approx(ARM_DELAY_S)
    for joint in (PAN, ELBOW):
        gap = doc["held_out_gap_rms_deg"][joint]
        assert gap["model"] > 1.0, gap
        assert gap["proposal"] < 0.2 * gap["model"], gap

    # A twin started with the proposal file is the twin the fit judged.
    params, delay_s = load_proposal(out)
    with_proposal = replay(held_out, load_model(), params, delay_s)
    again = math.degrees(gap_report(held_out, with_proposal, [PAN])[PAN]["gap_rms"])
    assert again == pytest.approx(doc["held_out_gap_rms_deg"][PAN]["proposal"])


def test_the_fit_refuses_a_recording_in_which_nothing_moved():
    from so101_sim.fit import fit

    with pytest.raises(ValueError, match="nothing to fit"):
        fit(_session(1, 2.0, joints=()))


def _started(monkeypatch, argv: list[str]) -> list[tuple[str, object]]:
    """What ``so101_sim.stack serve`` would start for ``argv``, in order. Nothing starts."""
    from so101_sim.stack import Session

    session = Session()
    started: list[tuple[str, object]] = []
    monkeypatch.setattr(session, "start_launches", lambda **kwargs: started.append(("launches", kwargs)))
    monkeypatch.setattr(session, "add_side", lambda command, **_kw: started.append(("side", command)))
    monkeypatch.setattr(session, "add_control", lambda command, **_kw: started.append(("control", command)))
    session.start_pipeline(argv)
    return started


def _twin_beside(started) -> list[list[str]]:
    return [command for kind, command in started if kind == "side" and "so101_sim.shadow_node" in command]


def test_with_twin_starts_the_twin_beside_the_real_arm_before_control(monkeypatch):
    from vla_pipeline.main import build_parser

    assert build_parser().parse_args(["--with-twin"]).with_twin
    started = _started(monkeypatch, ["--with-twin", "--text-commands"])
    kinds = [kind for kind, _ in started]
    (twin,) = _twin_beside(started)
    assert "--viewer" in twin
    assert started.index(("side", twin)) < kinds.index("control")
    # The arm stays the real one: its launch is not switched to the MuJoCo hardware.
    (launches,) = [kwargs for kind, kwargs in started if kind == "launches"]
    assert launches["digital_twin"] is False and launches["dry_run"] is False


def test_headless_keeps_the_twin_and_drops_its_window(monkeypatch):
    (twin,) = _twin_beside(_started(monkeypatch, ["--with-twin", "--headless", "--text-commands"]))
    assert "--viewer" not in twin


def test_without_the_flag_no_twin_starts_beside_the_arm(monkeypatch):
    assert _twin_beside(_started(monkeypatch, ["--text-commands"])) == []
