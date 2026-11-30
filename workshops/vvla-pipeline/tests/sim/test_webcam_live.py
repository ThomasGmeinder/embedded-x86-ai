# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# Portions of this file consist of AI-generated content. AI-assisted
# content has been reviewed and validated by the authors.

"""The real webcam through the camera launch, started three times in a row.

The laptop webcam's driver forgets its format when a stream stops, and
``v4l2_camera_node`` does not set a format when the camera already reports
the one it wants. So the second start in a row of the same node failed, and a
failed start deadlocks the driver until the machine is restarted
(``so101_sim/webcam.py``). The guard in front of the node now makes the node
set its format on every start. This is the test of that on the real device:
each start must deliver a frame, and none may leave the driver deadlocked.

It needs the webcam, so it runs with the docs tests:
``cd workshop && ./run_notebooks.sh --test``.
"""

from __future__ import annotations

import os
import subprocess

import pytest

from notebook_harness import PIPE_ROOT
from test_entry_points import BEHAVIOR_S, START_S, _close, _spawn, twin_domain  # noqa: F401

pytestmark = [pytest.mark.sim, pytest.mark.hw, pytest.mark.slow, pytest.mark.docs, pytest.mark.timeout(600)]
pytest.importorskip("pexpect")
pytest.importorskip("rclpy")

# The camera half of ``./run_pipeline.sh --digital-twin``: the mount webcam alone.
CAMERA_LAUNCH = (
    "exec .venv/bin/python $(which ros2) launch launch/strix_vla.launch.py "
    "arm:=false cameras:=true digital_twin:=true"
)


def test_the_webcam_delivers_a_frame_on_every_start_in_a_row(twin_domain, tmp_path):  # noqa: F811
    from so101_sim import webcam
    from vla_pipeline.utils.config import load_config

    camera = load_config()["cameras"]["mount"]
    stuck = webcam.deadlocked()
    if stuck:
        pytest.fail(
            f"the webcam driver is already deadlocked (process {stuck[0].pid} in {stuck[0].where}): "
            "restart the machine before this test",
            pytrace=False,
        )
    for start in (1, 2, 3):
        log = tmp_path / f"camera_launch_{start}.log"
        launch = _spawn(CAMERA_LAUNCH, PIPE_ROOT, log)
        try:
            # The guard's line, then the node's own: it found a format it does not want and set its own.
            launch.expect(r"\[webcam\] \S+ left at", timeout=START_S)
            launch.expect(r"Requesting format: \d+x\d+ YUYV", timeout=START_S)
            launch.expect(r"Starting camera", timeout=START_S)
            # The message type is named: without it the tool gives up at once
            # when it has not discovered the topic yet, instead of waiting.
            frame = subprocess.run(
                ["ros2", "topic", "echo", "--once", "--field", "height", camera["topic"], "sensor_msgs/msg/Image"],
                cwd=PIPE_ROOT, env=os.environ.copy(), capture_output=True, text=True, timeout=BEHAVIOR_S,
            )
            assert frame.returncode == 0, f"start {start}: no frame on {camera['topic']}: {frame.stderr[-2000:]}"
            # The tool prints the field on a line of its own, after any "A message was lost" notices.
            assert str(camera.get("height", 480)) in frame.stdout.splitlines(), frame.stdout
        finally:
            _close(launch)
            launch.logfile_read.close()
        assert webcam.deadlocked() == [], f"start {start} left the webcam driver deadlocked:\n{log.read_text()[-3000:]}"
