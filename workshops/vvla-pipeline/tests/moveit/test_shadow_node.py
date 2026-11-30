# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# Portions of this file consist of AI-generated content. AI-assisted
# content has been reviewed and validated by the authors.

"""The twin beside the arm, as the process ``--with-twin`` starts, on a live controller.

The arm here is the ros2_control twin of ``--digital-twin``: no real SO-101 is
attached to this machine. It has the motors of the model the twin beside it
loads, so the two must move alike. A gap here is an error in how the process
follows the controller, not a property of an arm.
"""

from __future__ import annotations

import math
import os
import signal
import subprocess
import sys

import pytest

import conftest
from conftest import next_message

pytestmark = pytest.mark.sim
launch = pytest.mark.launch(fixture=conftest.twin_bringup)


@launch
@pytest.mark.parametrize("window", [False, True], ids=["headless", "window"])
def test_the_twin_beside_the_ros2_control_twin_moves_like_it(arm, ros_node, tmp_path, window):
    """``window`` is the process as ``--with-twin`` starts it without ``--headless``:
    the twin is stepped under the MuJoCo window's lock, and the process must
    still end with status 0 after the window's thread is done."""
    from sensor_msgs.msg import JointState

    from so101_sim.shadow import ARM_JOINTS, MOVED_RAD, Recording, format_report, gap_report
    from so101_sim.shadow_node import TWIN_JOINT_STATES

    if window and not os.environ.get("DISPLAY"):
        pytest.fail("the twin's window needs a display: run this test from a desktop session (DISPLAY is unset)")
    assert arm.go_to_rest() == "arrived"
    record = tmp_path / "session.npz"
    log = open(tmp_path / "shadow_node.log", "w", encoding="utf-8")
    process = subprocess.Popen(
        [sys.executable, "-m", "so101_sim.shadow_node", "--record", str(record), *(["--viewer"] if window else [])],
        env=os.environ.copy(), stdout=log, stderr=subprocess.STDOUT,
    )
    try:
        # The first message on its topic: the twin is seated and following.
        first = next_message(ros_node, JointState, TWIN_JOINT_STATES)
        assert set(first.name) >= set(ARM_JOINTS)
        assert arm.go_to_named("ready") == "arrived"
        assert arm.go_to_rest() == "arrived"
    finally:
        process.send_signal(signal.SIGTERM)
        code = process.wait(timeout=30)
        log.close()
    output = (tmp_path / "shadow_node.log").read_text(encoding="utf-8")
    assert code == 0, output
    assert record.exists(), output
    assert "gap rms" in output, output

    recording = Recording.load(record)
    report = gap_report(recording)
    print(format_report(report))
    moved = [joint for joint in ARM_JOINTS if report[joint]["travel"] >= MOVED_RAD]
    assert len(moved) >= 3, report
    for joint in ARM_JOINTS:
        assert math.degrees(report[joint]["gap_rms"]) < GAP_RMS_DEG, (joint, report[joint])
        assert math.degrees(report[joint]["gap_max"]) < GAP_MAX_DEG, (joint, report[joint])


# The same model on both sides. What is left is the ros2_control twin's own
# MuJoCo (3.12, with the props on the table) against the Python one (3.15,
# without them). Measured 2026-11-30 over a move to ``ready`` and back: at
# most 0.02 degrees rms and 0.19 degrees at the worst cycle. The two defects
# this test found were far outside these bounds: a twin fed the controller's
# reference instead of its output ran 0.7 to 1.5 degrees rms off, and the arm
# model without the scene's collision exclusion 0.35 rms and 0.70 at worst.
GAP_RMS_DEG = 0.1
GAP_MAX_DEG = 0.5
