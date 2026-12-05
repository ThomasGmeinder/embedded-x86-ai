#!/usr/bin/env python3
"""Copies a job's output to its log and stops the job when its next progress line is overdue.

The job's output arrives on standard input. Every line is appended to the log
as it arrives. A line that matches --progress (a regular expression, searched
in the line) is a progress line: the job's own statement that one unit of work
is done. The watcher waits for the next progress line with a bound of its own:
--first seconds until the first one, --between seconds from one to the next.

When a bound passes without a progress line the job is stalled. The watcher
then writes that into the log, runs the --diagnose command (its output goes to
the log; meant for the state of the job's processes), runs the --stop command,
copies what the job still writes until its output closes, and exits with
status 9.

Each wait is one bounded wait (select) for data on the job's output; there is
no sleep and no retry. The watcher uses only the standard library, so that it
runs on the computer and in the container alike.

usage: job 2>&1 | progress_watch.py --log FILE --first S --between S
           [--progress REGEX] [--diagnose "command ..."] [--stop "command ..."]
"""

from __future__ import annotations

import argparse
import datetime
import os
import re
import select
import shlex
import subprocess
import sys
import time

STALL_EXIT = 9
DEFAULT_PROGRESS = r'^\[progress\]'


def _stamp() -> str:
    return datetime.datetime.now().strftime('%H:%M:%S')


class Watch:
    """Line splitting and the bound for the next progress line. No input or output of its own."""

    def __init__(self, progress: str, first_s: float, between_s: float, now_s: float):
        self.pattern = re.compile(progress)
        self.between_s = between_s
        self.deadline_s = now_s + first_s
        self.waiting_for = f'the first progress line (bound {first_s:g} s)'
        self.progress_lines = 0
        self.partial = b''

    def feed(self, data: bytes, now_s: float) -> list[str]:
        """Take a block of the job's output; return the complete lines in it."""
        self.partial += data
        *complete, self.partial = self.partial.split(b'\n')
        lines = [raw.decode(errors='replace') for raw in complete]
        for line in lines:
            # A progress bar redraws one line with carriage returns; its last state counts.
            if self.pattern.search(line.rsplit('\r', 1)[-1]):
                self.progress_lines += 1
                self.deadline_s = now_s + self.between_s
                self.waiting_for = f'progress line {self.progress_lines + 1} (bound {self.between_s:g} s)'
        return lines

    def rest(self) -> list[str]:
        """What is left when the output closes without a final line break."""
        left, self.partial = self.partial, b''
        return [left.decode(errors='replace')] if left else []


def _run(command: str, log, label: str) -> None:
    try:
        done = subprocess.run(shlex.split(command), capture_output=True, text=True, timeout=30, stdin=subprocess.DEVNULL)
        text = (done.stdout + done.stderr).rstrip() or f'(no output, exit status {done.returncode})'
    except (OSError, subprocess.TimeoutExpired) as error:
        text = f'({label} command failed: {error})'
    for line in text.splitlines():
        _emit(log, f'[watch] {label}: {line}')


def _emit(log, line: str) -> None:
    log.write(line + '\n')
    log.flush()
    sys.stdout.write(line + '\n')
    sys.stdout.flush()


def watch(args) -> int:
    fd = sys.stdin.fileno()
    state = Watch(args.progress, args.first, args.between, time.monotonic())
    stalled = False
    with open(args.log, 'a', buffering=1, errors='replace') as log:
        while True:
            if stalled:
                ready = [fd]  # the job was stopped: copy what is left until its output closes
            else:
                remaining = state.deadline_s - time.monotonic()
                ready = select.select([fd], [], [], max(remaining, 0.0))[0]
            if not ready:
                stalled = True
                _emit(log, f'[watch] {_stamp()} STALLED: no progress line arrived while waiting for {state.waiting_for}; '
                           f'{state.progress_lines} progress lines so far')
                if args.diagnose:
                    _run(args.diagnose, log, 'process state')
                if args.stop:
                    _run(args.stop, log, 'stop')
                continue
            data = os.read(fd, 65536)
            lines = state.feed(data, time.monotonic()) if data else state.rest()
            for line in lines:
                _emit(log, line)
            if not data:
                return STALL_EXIT if stalled else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--log', required=True)
    parser.add_argument('--first', type=float, required=True)
    parser.add_argument('--between', type=float, required=True)
    parser.add_argument('--progress', default=DEFAULT_PROGRESS)
    parser.add_argument('--diagnose', default='')
    parser.add_argument('--stop', default='')
    return watch(parser.parse_args())


if __name__ == '__main__':
    sys.exit(main())
