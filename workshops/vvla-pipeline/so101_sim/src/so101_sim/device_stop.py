# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# Portions of this file consist of AI-generated content. AI-assisted
# content has been reviewed and validated by the authors.

"""The guard in front of a webcam node: prepare the device, start the node, stop it with one signal.

``launch/strix_vla.launch.py`` starts ``v4l2_camera`` behind this process, for
``./run_pipeline.sh`` and for the digital-twin notebook.

- **Before the start**, with ``--webcam``: :func:`so101_sim.webcam.prepare`.
  It refuses when the webcam's driver is deadlocked, and it makes the node set
  its format, without which the AMD ISP driver fails the start and deadlocks.
  The node is not started when that raises.
- **At the stop**: ros2 launch signals this process. A second signal while the
  AMD ISP driver is in ``isp4sd_stop_stream`` leaves ``/dev/video0`` stuck.
  The camera runs in its own session, so a signal to the launch's process
  group does not reach it. The first SIGINT or SIGTERM here is forwarded as
  one SIGINT. Anything after that is ignored until the camera exits.
"""

from __future__ import annotations

import os
import shlex
import signal
import subprocess
import sys

USAGE = "usage: python -m so101_sim.device_stop [--webcam DEVICE WIDTHxHEIGHT FORMAT] -- CMD [ARGS...]"


def command_prefix(core: str = "", webcam: tuple[str, int, int, str] | None = None) -> str:
    """The launch prefix in front of ``v4l2_camera_node``, pinned to ``core`` when set.

    ``webcam`` is ``(device, width, height, pixel format)`` of the node behind
    the guard: the guard prepares that device before it starts the node.
    """
    guard = f"{sys.executable} -m so101_sim.device_stop"
    if webcam is not None:
        device, width, height, pixel_format = webcam
        guard += f" --webcam {shlex.quote(str(device))} {int(width)}x{int(height)} {shlex.quote(pixel_format)}"
    guard += " --"
    core = str(core or "").strip()
    if not core:
        return guard
    return f"taskset -c {core} {guard}"


def _prepare_webcam(options: list[str]) -> None:
    """``--webcam DEVICE WIDTHxHEIGHT FORMAT``: prepare the device, or exit without starting the node."""
    if not options:
        return
    if len(options) != 4 or options[0] != "--webcam":
        raise SystemExit(USAGE)
    from so101_sim import webcam

    device, size, pixel_format = options[1:]
    width, _, height = size.partition("x")
    try:
        print(f"[webcam] {webcam.prepare(device, int(width), int(height), pixel_format)}", flush=True)
    except (webcam.WebcamDeadlocked, webcam.WebcamBusy, OSError, ValueError) as error:
        raise SystemExit(f"[webcam] {device} was not started: {error}") from None


def main() -> None:
    """Prepare the webcam when asked, run ``argv`` after ``--`` and stop it with one SIGINT."""
    if "--" not in sys.argv:
        raise SystemExit(USAGE)
    split = sys.argv.index("--")
    cmd = sys.argv[split + 1:]
    if not cmd:
        raise SystemExit(USAGE)
    _prepare_webcam(sys.argv[1:split])
    if os.getpgrp() != os.getpid():
        try:
            os.setsid()
        except OSError:
            pass
    # The camera must not inherit a blocked SIGINT: that mask is copied at
    # fork, and a blocked stop signal never reaches the driver.
    camera_holder: list[subprocess.Popen | None] = [None]
    sent = False
    requested = False

    def _send() -> None:
        nonlocal sent
        camera = camera_holder[0]
        if sent or camera is None:
            return
        sent = True
        try:
            os.kill(camera.pid, signal.SIGINT)
        except ProcessLookupError:
            pass

    def _forward(_signum, _frame) -> None:
        nonlocal requested
        requested = True
        _send()

    signal.signal(signal.SIGINT, _forward)
    signal.signal(signal.SIGTERM, _forward)
    camera_holder[0] = subprocess.Popen(cmd, start_new_session=True)
    if requested:
        _send()
    code = camera_holder[0].wait()
    raise SystemExit(code if code >= 0 else 128 - code)


if __name__ == "__main__":
    main()
