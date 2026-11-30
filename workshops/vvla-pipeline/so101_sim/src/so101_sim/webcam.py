# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# Portions of this file consist of AI-generated content. AI-assisted
# content has been reviewed and validated by the authors.

"""The laptop webcam's driver, ``amd_isp4_capture``: what it needs before a start.

Two properties of the driver decide whether the webcam works
(``drivers/media/platform/amd/isp4/`` in the kernel source):

- **It forgets the format when a stream stops.** ``isp4sd_stop_stream`` zeroes
  the width and height it holds. The next stream starts only if the program
  sets the format again (``VIDIOC_S_FMT``) first. ``v4l2_camera_node`` does not
  when the camera already reports the format it wants ("Do not apply if camera
  already runs at given pixel format"), which is the case whenever the last
  user was the same node. Of 43 starts of that node logged on the development
  machine, the 5 that found another format streamed and the 38 that found
  their own never delivered a frame.
- **A failed start never returns.** ``isp4sd_start_stream`` holds a lock and, on
  failure, calls ``isp4sd_stop_stream``, which takes the same lock. The task
  stays in the kernel, cannot be killed, and holds ``/dev/video0`` until the
  machine is restarted. Every later program that opens the webcam gets stuck
  behind it.

So :func:`prepare` is called before the node starts. It refuses when the
driver is already deadlocked, and it leaves the camera in the driver's other
pixel format, so the node finds a format it does not want and sets its own.

    python -m so101_sim.webcam            # who holds the webcam, and is the driver deadlocked

This module uses the standard library only: the launch's guard imports it.
"""

from __future__ import annotations

import argparse
import errno
import fcntl
import os
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

AMD_ISP_DRIVER = "amd_isp_capture"
# The two pixel formats the driver has (isp4vid_formats in isp4_video.c).
_OTHER_FORMAT = {"YUYV": "NV12", "NV12": "YUYV"}
# The prefix of the driver's own kernel functions.
_DRIVER_FUNCTIONS = "isp4"
# Where a program sits that closed the webcam while the driver was deadlocked.
_STUCK_BEHIND = ("_vb2_fop_release",)

# linux/videodev2.h, checked against the system headers on 2026-11-30.
_VIDIOC_QUERYCAP = 0x80685600
_VIDIOC_S_FMT = 0xC0D05605
_CAPABILITY_BYTES = 104
_FORMAT_BYTES = 208
_PIX_OFFSET = 8  # of the format union inside struct v4l2_format
_VIDEO_CAPTURE = 1


class WebcamDeadlocked(RuntimeError):
    """The driver holds a task that will never return. Only a restart frees the webcam."""


class WebcamBusy(RuntimeError):
    """Another program is streaming from the webcam."""


@dataclass(frozen=True)
class Task:
    """One task (thread) as ``/proc`` shows it to its owner."""

    pid: int
    tid: int
    name: str
    where: str  # the kernel function it waits in


def _tasks(proc: Path):
    """``(pid, tid, name, state, where)`` of every task whose files this user can read."""
    for process in proc.iterdir():
        if not process.name.isdigit():
            continue
        try:
            threads = list((process / "task").iterdir())
        except OSError:
            continue
        for thread in threads:
            try:
                stat = (thread / "stat").read_text()
                where = (thread / "wchan").read_text().strip()
            except OSError:
                continue
            # "pid (name) state ...": the name may hold spaces and brackets.
            name = stat[stat.index("(") + 1 : stat.rindex(")")]
            state = stat[stat.rindex(")") + 2 :].split(" ", 1)[0]
            yield int(process.name), int(thread.name), name, state, where


def deadlocked(proc: Path = Path("/proc")) -> list[Task]:
    """The tasks the driver holds for good, and the ones stuck behind them.

    A task in uninterruptible sleep (state ``D``) inside one of the driver's
    own functions. In normal use nothing waits there: a stream is started and
    stopped under the video queue's lock, so the driver's lock is never
    contended. The list is empty when the driver is not deadlocked. The kernel
    shows where a task waits to its owner only, so a deadlock caused by
    another user's program is not seen here.
    """
    held, behind = [], []
    for pid, tid, name, state, where in _tasks(proc):
        if state != "D":
            continue
        if where.startswith(_DRIVER_FUNCTIONS):
            held.append(Task(pid, tid, name, where))
        elif where in _STUCK_BEHIND:
            behind.append(Task(pid, tid, name, where))
    return held + behind if held else []


def holders(device: str, proc: Path = Path("/proc")) -> list[tuple[int, str]]:
    """``(pid, name)`` of this user's processes that have ``device`` open."""
    target = os.path.realpath(device)
    found = []
    for process in proc.iterdir():
        if not process.name.isdigit():
            continue
        try:
            links = [os.readlink(fd) for fd in (process / "fd").iterdir()]
            name = (process / "comm").read_text().strip()
        except OSError:
            continue
        if target in links:
            found.append((int(process.name), name))
    return sorted(found)


def require_usable(proc: Path = Path("/proc")) -> None:
    """Raise :class:`WebcamDeadlocked` when the driver holds a task for good."""
    stuck = deadlocked(proc)
    if stuck:
        first = stuck[0]
        others = len(stuck) - 1
        raise WebcamDeadlocked(
            f"the webcam driver is deadlocked: process {first.pid} ({first.name}) will never return from "
            f"{first.where}" + (f", and {others} more are stuck behind it" if others else "")
            + ". No program can use the webcam until the machine is restarted. Not opening it."
        )


def _fourcc(code: str) -> int:
    return int.from_bytes(code.encode("ascii"), "little")


def _driver(fd: int, ioctl) -> str:
    capability = bytearray(_CAPABILITY_BYTES)
    ioctl(fd, _VIDIOC_QUERYCAP, capability)
    return bytes(capability[:16]).split(b"\0", 1)[0].decode("ascii", "replace")


def _set_format(fd: int, ioctl, pixel_format: str, width: int, height: int) -> tuple[str, int, int]:
    """``VIDIOC_S_FMT``; the format the driver settled on."""
    request = bytearray(_FORMAT_BYTES)
    struct.pack_into("<I", request, 0, _VIDEO_CAPTURE)
    struct.pack_into("<III", request, _PIX_OFFSET, width, height, _fourcc(pixel_format))
    ioctl(fd, _VIDIOC_S_FMT, request)
    got_width, got_height, got_code = struct.unpack_from("<III", request, _PIX_OFFSET)
    return got_code.to_bytes(4, "little").decode("ascii", "replace"), got_width, got_height


def prepare(
    device: str, width: int, height: int, pixel_format: str,
    *, proc: Path = Path("/proc"), open_device=os.open, close_device=os.close, ioctl=fcntl.ioctl,
) -> str:
    """Make ``device`` ready for a node that will ask for ``pixel_format`` at ``width`` x ``height``.

    Returns one sentence saying what was done. Raises :class:`WebcamDeadlocked`
    before the device is opened when the driver is deadlocked, and
    :class:`WebcamBusy` when another program is streaming. A camera of another
    driver is left as it is.
    """
    require_usable(proc)
    fd = open_device(device, os.O_RDWR | os.O_NONBLOCK)
    try:
        driver = _driver(fd, ioctl)
        if driver != AMD_ISP_DRIVER:
            return f"{device} is driven by {driver}: left as it is"
        other = _OTHER_FORMAT.get(pixel_format)
        if other is None:
            raise ValueError(f"{AMD_ISP_DRIVER} has no pixel format {pixel_format!r}: {sorted(_OTHER_FORMAT)}")
        try:
            got = _set_format(fd, ioctl, other, width, height)
        except OSError as error:
            if error.errno != errno.EBUSY:
                raise
            users = ", ".join(f"{pid} ({name})" for pid, name in holders(device, proc)) or "a program of another user"
            raise WebcamBusy(f"{device} is streaming for {users}: its format cannot be set") from None
        return (
            f"{device} left at {got[0]} {got[1]}x{got[2]}, so the camera node sets {pixel_format} itself "
            f"before it starts ({AMD_ISP_DRIVER} forgets the format when a stream stops)"
        )
    finally:
        close_device(fd)


def main() -> None:
    parser = argparse.ArgumentParser(description="Who holds the webcam, and is its driver deadlocked")
    parser.add_argument("--device", default="/dev/video0")
    args = parser.parse_args()
    users = holders(args.device)
    if users:
        print(f"{args.device} is open in: " + ", ".join(f"{pid} ({name})" for pid, name in users))
    else:
        print(f"{args.device} is not open in any process of this user.")
    stuck = deadlocked()
    if not stuck:
        print("The webcam driver holds no task: not deadlocked.")
        return
    print("The webcam driver is DEADLOCKED. These tasks will not return until the machine is restarted:")
    for task in stuck:
        print(f"  process {task.pid} ({task.name}), waiting in {task.where}")
    sys.exit(1)


if __name__ == "__main__":
    main()
