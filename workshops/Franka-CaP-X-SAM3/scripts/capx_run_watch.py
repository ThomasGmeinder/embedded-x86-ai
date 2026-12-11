#!/usr/bin/env python3
"""Watches one CaP-X run from the computer, without polling.

Progress is every file CaP-X writes in its results folder or in one of the
trial folders in it. The watcher prints a line for the writes that mark a
step of the run (file and line of CaP-X's code that makes each write):

- a trial starts:      initial_prompt.txt in the results folder, written
                       before the writer is asked (capx/envs/trial.py:480);
                       in a run of a fixed program (CaP-X's oracle code, no
                       writer) it is oracle_code.py (capx/envs/trial.py:723)
- the first program:   all_responses.json in the results folder, written
                       once the trial's first program is there, from the
                       writer or fixed (capx/envs/trial.py:761)
- a turn was saved:    summary.txt in a trial folder, once per save
                       (capx/utils/launch_utils.py:411). CaP-X names the
                       folder after the trial number and the reward, so a
                       later turn with a reward that occurred before writes
                       into the folder that already exists. The first save
                       into a new folder can be written before the watch on
                       that folder is set; the "new result folder" line
                       stands for it.
- a trial ended:       video_combined.mp4 in a trial folder
                       (capx/envs/trial.py:197; the config records video).
                       A trial that CaP-X ends by its own time limit writes
                       no video and gets no such line.

Each wait has its own limit: --first until the results folder appears and
until the first file is written in it, --between from one written file to the
next. If a limit passes with nothing written, the run is stalled: the watcher
stops the container, says so and exits with status 3.

When CaP-X writes its completion flag (aaa_done_flag), the watcher records
the container's processes (capx_stall_snapshot.snapshot), stops the
perception servers that CaP-X left running (its child processes, which catch
the stop signal and do not exit; see the snapshot), and waits --stop seconds
for the container to end. If it does not end, the container is stopped.

The waits are kernel file-system events (inotify through ctypes); the progress
lines are printed as each event arrives.

Usage:
  capx_run_watch.py <results parent folder> <results folder name> <snapshot file> \
      [--trials N] [--first 120] [--between 60] [--stop 30] [--image ryzerdocker]
"""

from __future__ import annotations

import argparse
import ctypes
import datetime
import os
import re
import select
import subprocess
import sys
import time
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

from capx_stall_snapshot import (  # noqa: E402
    COMPLETION_FLAG, IN_CREATE, IN_ISDIR, IN_MOVED_TO, _EVENT, _libc, _run, snapshot,
)

IN_CLOSE_WRITE = 0x00000008
STALL_EXIT = 3

TURN_PREFIX = "trial_"
# The file whose writing marks a trial's start, and what the line says of it.
TRIAL_START_FILES = {
    "initial_prompt.txt": "CaP-X wrote the trial's first prompt",
    "oracle_code.py": "CaP-X wrote the trial's fixed program (oracle code, no writer)",
}
FIRST_PROGRAM_FILE = "all_responses.json"
SAVE_FILE = "summary.txt"
TRIAL_END_FILE = "video_combined.mp4"
TRIAL_FOLDER = re.compile(r"^trial_(\d+)_sandboxrc_(-?\d+)_reward_([-0-9.]+)_taskcompleted_(\d)")

# The leftover-process killer runs inside the container. It is sent on standard
# input, so that its own command line holds none of the names it looks for.
KILL_CHILDREN_OF_CAPX = r'''
import os, signal
def cmd(pid):
    try:
        return open(f"/proc/{pid}/cmdline", "rb").read().replace(b"\0", b" ").decode(errors="replace")
    except OSError:
        return ""
def ppid(pid):
    try:
        return int(open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()[1])
    except (OSError, ValueError, IndexError):
        return -1
needle = "launch" + ".py"
pids = [int(p) for p in os.listdir("/proc") if p.isdigit()]
capx = [p for p in pids if needle in cmd(p)]
killed = []
for p in pids:
    if ppid(p) in capx and "resource_tracker" not in cmd(p):
        os.kill(p, signal.SIGKILL)
        killed.append(p)
print("killed children of CaP-X:", killed)
'''


class Event(NamedTuple):
    """One thing the kernel reported in a watched folder."""

    folder: str   # "" for the folder the watch was opened on, else the sub-folder's name
    name: str     # the entry that was created, moved in, or written and closed
    is_dir: bool
    closed: bool  # a file was written and then closed
    moved: bool   # the entry was moved into the folder


class FolderEvents:
    """One inotify queue on a folder and on the sub-folders added to it, kept
    open, so that no event between two waits is lost."""

    def __init__(self, folder: str):
        self.root = folder
        self.libc = _libc()
        self.fd = self.libc.inotify_init1(0)
        if self.fd < 0:
            raise OSError(ctypes.get_errno(), "inotify_init1 failed")
        self.watched: dict[int, str] = {}
        # Every event the kernel reports is kept until a wait takes it, so that
        # one read of several events loses none of them.
        self.queue: list[Event] = []
        try:
            self._watch(folder, "")
        except OSError:
            os.close(self.fd)
            raise

    def _watch(self, path: str, key: str) -> None:
        wd = self.libc.inotify_add_watch(self.fd, path.encode(), IN_CREATE | IN_MOVED_TO | IN_CLOSE_WRITE)
        if wd < 0:
            raise OSError(ctypes.get_errno(), f"inotify_add_watch failed on {path}")
        self.watched[wd] = key

    def add(self, name: str) -> None:
        """Also report what happens inside the sub-folder `name`."""
        self._watch(os.path.join(self.root, name), name)

    def close(self) -> None:
        os.close(self.fd)

    def next(self, timeout_s: float, accept=None) -> Event | None:
        """The next event (the next one for which accept(event) is true, if
        accept is given), or None if timeout_s passes first."""
        deadline = time.monotonic() + timeout_s
        while True:
            while self.queue:
                event = self.queue.pop(0)
                if accept is None or accept(event):
                    return event
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            ready, _, _ = select.select([self.fd], [], [], remaining)
            if not ready:
                return None
            buffer = os.read(self.fd, 65536)
            offset = 0
            while offset < len(buffer):
                wd, mask, _, length = _EVENT.unpack_from(buffer, offset)
                raw = buffer[offset + _EVENT.size: offset + _EVENT.size + length]
                offset += _EVENT.size + length
                name = raw.rstrip(b"\0").decode()
                if name and wd in self.watched:
                    self.queue.append(Event(self.watched[wd], name, bool(mask & IN_ISDIR),
                                            bool(mask & IN_CLOSE_WRITE), bool(mask & IN_MOVED_TO)))


def _clock(epoch_s: float) -> str:
    return datetime.datetime.fromtimestamp(epoch_s).strftime("%H:%M:%S")


def _state(folder: str) -> str:
    match = TRIAL_FOLDER.match(folder)
    if not match:
        return folder
    # CaP-X puts its sandbox return code in the folder name; it is not 0 when
    # the written program raised an error.
    failed = "" if match.group(2) == "0" else ", the program raised an error"
    return f"trial {match.group(1)}, reward {match.group(3)}, task completed {match.group(4)}{failed}"


class RunProgress:
    """What the files CaP-X writes say about the run. It does no input or
    output: it is given each event with the time it arrived and returns the
    line to print for it, or None."""

    def __init__(self, trials: int | None = None):
        self.trials = trials
        self.started = 0
        self.first_start_s: float | None = None
        self.ended: list[str] = []
        self.completed = 0

    def _of(self) -> str:
        return f" of {self.trials}" if self.trials else ""

    def line(self, event: Event, now_s: float) -> str | None:
        if event.folder == "":
            if event.name in TRIAL_START_FILES and event.closed:
                self.started += 1
                if self.first_start_s is None:
                    self.first_start_s = now_s
                return f"trial start {self.started}{self._of()}: {TRIAL_START_FILES[event.name]}"
            if event.name == FIRST_PROGRAM_FILE and event.closed:
                return "the trial's first program is there"
            if event.is_dir and event.name.startswith(TURN_PREFIX):
                return f"new result folder ({_state(event.name)})"
            return None
        if event.name == SAVE_FILE and event.closed:
            return f"turn saved ({_state(event.folder)})"
        if event.name == TRIAL_END_FILE and (event.closed or event.moved):
            match = TRIAL_FOLDER.match(event.folder)
            trial = match.group(1) if match else event.folder
            if trial in self.ended:
                return None
            self.ended.append(trial)
            if match and match.group(4) == "1":
                self.completed += 1
            line = (f"trial ended ({_state(event.folder)}); ended {len(self.ended)}{self._of()}, "
                    f"task completed in {self.completed}")
            if self.first_start_s is not None:
                elapsed = now_s - self.first_start_s
                line += f"; {elapsed:.0f} s since the first trial started"
                if self.trials and len(self.ended) < self.trials:
                    projected = self.first_start_s + elapsed / len(self.ended) * self.trials
                    line += f"; projected end of the trials {_clock(projected)}"
            return line
        return None


def _stamp() -> str:
    return datetime.datetime.now().strftime("%H:%M:%S")


def _container_ids(image: str) -> list[str]:
    return _run(["docker", "ps", "-q", "--filter", f"ancestor={image}"]).split()


def stop_capx_children(container: str) -> str:
    done = subprocess.run(["docker", "exec", "-i", container, "python3", "-"],
                          input=KILL_CHILDREN_OF_CAPX, capture_output=True, text=True, timeout=60)
    return (done.stdout + done.stderr).strip() or f"(no output, exit {done.returncode})"


def watch(args) -> int:
    results = os.path.join(args.parent, args.results)
    parent = FolderEvents(args.parent)
    try:
        # The results folder is new for this run: an earlier run's folder is
        # moved aside by the container script before CaP-X makes this one.
        print(f"[{_stamp()}] waiting for the results folder {args.results} (limit {args.first:g} s)", flush=True)
        found = parent.next(args.first, lambda event: event.name == args.results)
    finally:
        parent.close()
    if found is None:
        print(f"[{_stamp()}] STALLED: no results folder within {args.first:g} s; stopping the container", flush=True)
        _stop_container(args.image)
        return STALL_EXIT
    print(f"[{_stamp()}] CaP-X made the results folder", flush=True)

    tree = FolderEvents(results)
    progress = RunProgress(args.trials)
    try:
        limit = args.first
        waited_from = time.monotonic()
        longest = 0.0
        while True:
            event = tree.next(limit)
            now = time.monotonic()
            if event is None:
                print(f"[{_stamp()}] STALLED: CaP-X wrote no file for {limit:g} s "
                      f"(the longest wait before that was {longest:.1f} s; {progress.started} trials started, "
                      f"{len(progress.ended)} ended); stopping the container", flush=True)
                _stop_container(args.image)
                return STALL_EXIT
            longest = max(longest, now - waited_from)
            waited_from = now
            limit = args.between
            if event.folder == "" and event.name == COMPLETION_FLAG:
                print(f"[{_stamp()}] completion flag written by CaP-X: {progress.started} trials started, "
                      f"{len(progress.ended)} ended, task completed in {progress.completed}; "
                      f"the longest wait between two written files was {longest:.1f} s", flush=True)
                snapshot(args.image, args.snapshot)
                for cid in _container_ids(args.image):
                    print(f"[{_stamp()}] stopping leftover CaP-X child processes: {stop_capx_children(cid)}", flush=True)
                return _wait_for_exit(args.image, args.stop)
            if event.folder == "" and event.is_dir and event.name.startswith(TURN_PREFIX):
                tree.add(event.name)
                # Read the state after subscribing: a trial's last video may
                # have been written before the watch on its folder was set.
                # RunProgress counts each trial's end once.
                if os.path.exists(os.path.join(results, event.name, TRIAL_END_FILE)):
                    tree.queue.append(Event(event.name, TRIAL_END_FILE, False, False, True))
            line = progress.line(event, time.time())
            if line:
                print(f"[{_stamp()}] {line}", flush=True)
    finally:
        tree.close()


def _wait_for_exit(image: str, stop_s: float) -> int:
    """Wait for the container to end, with a limit; stop it if it does not."""
    for cid in _container_ids(image):
        try:
            subprocess.run(["docker", "wait", cid], capture_output=True, text=True, timeout=stop_s)
            print(f"[{_stamp()}] container {cid} ended on its own", flush=True)
        except subprocess.TimeoutExpired:
            print(f"[{_stamp()}] container {cid} did not end within {stop_s:g} s; stopping it", flush=True)
            subprocess.run(["docker", "kill", cid], capture_output=True, text=True)
    return 0


def _stop_container(image: str) -> None:
    for cid in _container_ids(image):
        subprocess.run(["docker", "kill", cid], capture_output=True, text=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("parent")
    parser.add_argument("results")
    parser.add_argument("snapshot")
    parser.add_argument("--trials", type=int, default=None)
    parser.add_argument("--first", type=float, default=120.0)
    parser.add_argument("--between", type=float, default=60.0)
    parser.add_argument("--stop", type=float, default=30.0)
    parser.add_argument("--image", default="ryzerdocker")
    args = parser.parse_args()
    return watch(args)


if __name__ == "__main__":
    sys.exit(main())
