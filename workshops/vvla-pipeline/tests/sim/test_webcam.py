# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# Portions of this file consist of AI-generated content. AI-assisted
# content has been reviewed and validated by the authors.

"""What the webcam's driver needs before a start, on a stand-in ``/proc`` and a stand-in device.

These tests prove the decisions of ``so101_sim.webcam``: which tasks count as a
deadlock, that a deadlocked driver is not opened, and which format request is
sent. They do not prove that the real driver then streams. That is
``tests/sim/test_webcam_live.py``, which needs the webcam.
"""

from __future__ import annotations

import errno
import struct

import pytest

from so101_sim import webcam

pytestmark = pytest.mark.sim

DEVICE = "/dev/video0"


def _task(proc, pid: int, name: str, state: str, where: str, opens: str | None = None) -> None:
    """One single-threaded process in a stand-in ``/proc``."""
    thread = proc / str(pid) / "task" / str(pid)
    thread.mkdir(parents=True)
    (thread / "stat").write_text(f"{pid} ({name}) {state} 1 {pid} {pid} 0 -1 4194304\n")
    (thread / "wchan").write_text(where)
    (proc / str(pid) / "comm").write_text(name + "\n")
    fds = proc / str(pid) / "fd"
    fds.mkdir()
    if opens:
        (fds / "3").symlink_to(opens)


@pytest.fixture
def proc(tmp_path):
    root = tmp_path / "proc"
    root.mkdir()
    (root / "self").mkdir()  # not a process directory
    return root


class Device:
    """A stand-in video device: answers the two requests ``prepare`` makes."""

    def __init__(self, driver: str = webcam.AMD_ISP_DRIVER, busy: bool = False):
        self.driver = driver
        self.busy = busy
        self.opened: list[str] = []
        self.closed: list[int] = []
        self.formats: list[tuple[int, int, int, str]] = []

    def open(self, path, _flags) -> int:
        self.opened.append(path)
        return 7

    def close(self, fd) -> None:
        self.closed.append(fd)

    def ioctl(self, fd, request, buffer) -> None:
        assert fd == 7
        if request == webcam._VIDIOC_QUERYCAP:
            assert len(buffer) == 104
            buffer[: len(self.driver)] = self.driver.encode()
            return
        assert request == webcam._VIDIOC_S_FMT and len(buffer) == 208
        if self.busy:
            raise OSError(errno.EBUSY, "Device or resource busy")
        (kind,) = struct.unpack_from("<I", buffer, 0)
        width, height, code = struct.unpack_from("<III", buffer, 8)
        self.formats.append((kind, width, height, code.to_bytes(4, "little").decode()))

    def prepare(self, proc, pixel_format: str = "YUYV") -> str:
        return webcam.prepare(
            DEVICE, 640, 480, pixel_format,
            proc=proc, open_device=self.open, close_device=self.close, ioctl=self.ioctl,
        )


def test_a_task_held_in_the_driver_is_a_deadlock_with_those_stuck_behind_it(proc):
    _task(proc, 10, "v4l2_camera_nod", "D", "isp4sd_stop_stream", opens=DEVICE)
    _task(proc, 11, "python", "D", "_vb2_fop_release")
    _task(proc, 12, "v4l2_camera_nod", "S", "__video_do_ioctl", opens=DEVICE)
    _task(proc, 13, "kworker", "D", "io_schedule")
    _task(proc, 14, "bash", "S", "do_wait")

    stuck = webcam.deadlocked(proc)
    assert [(task.pid, task.where) for task in stuck] == [(10, "isp4sd_stop_stream"), (11, "_vb2_fop_release")]
    with pytest.raises(webcam.WebcamDeadlocked) as refused:
        webcam.require_usable(proc)
    message = str(refused.value)
    assert "process 10 (v4l2_camera_nod)" in message and "isp4sd_stop_stream" in message
    assert "1 more" in message and "restarted" in message
    assert webcam.holders(DEVICE, proc) == [(10, "v4l2_camera_nod"), (12, "v4l2_camera_nod")]


def test_a_program_closing_a_camera_is_no_deadlock_without_a_task_held_in_the_driver(proc):
    """Closing any camera waits in ``_vb2_fop_release`` for a moment. The deadlock is the task inside the driver."""
    _task(proc, 11, "python", "D", "_vb2_fop_release")
    _task(proc, 12, "cheese", "S", "isp4sd_stop_stream")  # in the driver, and interruptible: it returns
    assert webcam.deadlocked(proc) == []
    webcam.require_usable(proc)


def test_a_process_name_with_spaces_and_brackets_is_read(proc):
    _task(proc, 10, "my (odd) name", "D", "isp4sd_stop_stream")
    assert [task.name for task in webcam.deadlocked(proc)] == ["my (odd) name"]


def test_a_deadlocked_driver_is_not_opened(proc):
    _task(proc, 10, "v4l2_camera_nod", "D", "isp4sd_stop_stream", opens=DEVICE)
    device = Device()
    with pytest.raises(webcam.WebcamDeadlocked):
        device.prepare(proc)
    assert device.opened == []


@pytest.mark.parametrize("wanted, left", [("YUYV", "NV12"), ("NV12", "YUYV")])
def test_the_camera_is_left_in_the_other_format_so_the_node_sets_its_own(proc, wanted, left):
    """The node skips its format request when the camera already reports what it wants."""
    device = Device()
    said = device.prepare(proc, wanted)
    assert device.formats == [(1, 640, 480, left)]  # one request: video capture, the size, the other format
    assert device.opened == [DEVICE] and device.closed == [7]
    assert f"left at {left} 640x480" in said and wanted in said


def test_a_camera_of_another_driver_is_left_as_it_is(proc):
    device = Device(driver="uvcvideo")
    assert "uvcvideo" in device.prepare(proc)
    assert device.formats == []
    assert device.closed == [7]


def test_a_streaming_camera_is_reported_busy_with_the_programs_that_hold_it(proc):
    _task(proc, 20, "cheese", "S", "do_poll", opens=DEVICE)
    device = Device(busy=True)
    with pytest.raises(webcam.WebcamBusy, match=r"20 \(cheese\)"):
        device.prepare(proc)
    assert device.closed == [7]


def test_a_format_the_driver_does_not_have_is_refused(proc):
    device = Device()
    with pytest.raises(ValueError, match="MJPG"):
        device.prepare(proc, "MJPG")
    assert device.formats == [] and device.closed == [7]


def test_the_direct_camera_does_not_open_a_deadlocked_webcam(monkeypatch, caplog):
    """``cameras.<role>.use_ros2: false``: OpenCV opens the device. Not while the driver is deadlocked."""
    import cv2

    from vla_pipeline.vision.camera import DirectCamera

    def refuse(*_args):
        raise webcam.WebcamDeadlocked("the webcam driver is deadlocked: process 10")

    opened = []
    monkeypatch.setattr(webcam, "require_usable", refuse)
    monkeypatch.setattr(cv2, "VideoCapture", lambda *args: opened.append(args))
    with caplog.at_level("ERROR"):
        camera = DirectCamera("mount", "/dev/video0", 640, 480, 30, reopen_interval_s=0.0)
        assert camera.read() == (False, None)
        assert camera.read() == (False, None)
    assert opened == []
    assert camera.retry_at() is not None
    # Said once, not on every read.
    assert [r.getMessage() for r in caplog.records].count("[camera:mount] the webcam driver is deadlocked: process 10") == 1
