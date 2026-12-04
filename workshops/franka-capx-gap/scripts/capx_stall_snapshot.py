#!/usr/bin/env python3
"""Records the processes of the Ryzers container at the moment CaP-X writes
its completion flag, so that a stall after the work is done can be read.

It waits on the kernel's file-system events (inotify, through ctypes; no
polling and no sleep): first for CaP-X's trial folder to appear in the
results folder of the writer, then for the completion flag folder
(aaa_done_flag, written by capx/envs/runner.py after the last trial). Then it
writes `docker top` and `ps` for each running container of the image, and
exits. If the flag never appears within --timeout seconds it exits with 1.

Usage:
  capx_stall_snapshot.py <results parent folder> <trial folder name> <out file> [--timeout 600] [--image ryzerdocker]
"""

from __future__ import annotations

import argparse
import ctypes
import datetime
import os
import select
import struct
import subprocess
import sys
import time

IN_CREATE = 0x00000100
IN_MOVED_TO = 0x00000080
IN_ISDIR = 0x40000000
_EVENT = struct.Struct("iIII")  # wd, mask, cookie, length

COMPLETION_FLAG = "aaa_done_flag"


def _libc():
    return ctypes.CDLL("libc.so.6", use_errno=True)


def wait_for_child(folder: str, name: str, timeout_s: float, existing_counts: bool = True) -> bool:
    """Return True when an entry called `name` exists in `folder` (at once if
    it already does and existing_counts is set, else when the kernel reports
    its creation or move), False if timeout_s passes first. With
    existing_counts False an entry that was there before the call is not
    taken: it is an earlier run's folder."""
    if existing_counts and os.path.exists(os.path.join(folder, name)):
        return True
    libc = _libc()
    fd = libc.inotify_init1(0)
    if fd < 0:
        raise OSError(ctypes.get_errno(), "inotify_init1 failed")
    try:
        if libc.inotify_add_watch(fd, folder.encode(), IN_CREATE | IN_MOVED_TO) < 0:
            raise OSError(ctypes.get_errno(), f"inotify_add_watch failed on {folder}")
        # The entry may have appeared between the first check and the watch.
        if existing_counts and os.path.exists(os.path.join(folder, name)):
            return True
        deadline = time.monotonic() + timeout_s
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            ready, _, _ = select.select([fd], [], [], remaining)
            if not ready:
                return False
            buffer = os.read(fd, 65536)
            offset = 0
            while offset < len(buffer):
                _, _, _, length = _EVENT.unpack_from(buffer, offset)
                raw = buffer[offset + _EVENT.size: offset + _EVENT.size + length]
                offset += _EVENT.size + length
                if raw.rstrip(b"\0").decode() == name:
                    return True
    finally:
        os.close(fd)


def _run(args: list[str]) -> str:
    try:
        done = subprocess.run(args, capture_output=True, text=True, timeout=60)
        return (done.stdout + done.stderr).rstrip() or f"(no output, exit {done.returncode})"
    except (OSError, subprocess.SubprocessError) as failure:
        return f"(could not run {args[0]}: {failure})"


def snapshot(image: str, out_path: str) -> None:
    stamp = datetime.datetime.now().strftime("%H:%M:%S")
    ids = _run(["docker", "ps", "-q", "--filter", f"ancestor={image}"]).split()
    with open(out_path, "a") as out:
        out.write(f"=== completion flag seen at {stamp}; containers of {image}: {ids or 'none'}\n")
        for cid in ids:
            out.write(f"--- docker top {cid}\n{_run(['docker', 'top', cid])}\n")
            out.write(f"--- ps inside {cid}\n"
                      f"{_run(['docker', 'exec', cid, 'ps', '-eo', 'pid,ppid,stat,etime,args'])}\n")
            # Name, state, threads, and the signals each process ignores (SigIgn)
            # or catches (SigCgt), read from the kernel's own record.
            out.write(f"--- /proc status inside {cid} (SigCgt and SigIgn are bit masks of signals)\n"
                      + _run(["docker", "exec", cid, "sh", "-c",
                              'for d in /proc/[0-9]*; do echo "== $(basename $d) $(tr "\\0" " " < $d/cmdline | cut -c1-90)"; '
                              'grep -E "^(State|Threads|SigIgn|SigCgt)" $d/status 2>/dev/null; done']) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("parent")
    parser.add_argument("trial_folder")
    parser.add_argument("out")
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--image", default="ryzerdocker")
    args = parser.parse_args()

    # Only a folder created after this watch starts is this run's: the earlier
    # run's folder is moved aside by the container script at its start.
    if not wait_for_child(args.parent, args.trial_folder, args.timeout, existing_counts=False):
        print(f"no trial folder {args.trial_folder} within {args.timeout:g} s", flush=True)
        return 1
    trial = os.path.join(args.parent, args.trial_folder)
    if not wait_for_child(trial, COMPLETION_FLAG, args.timeout):
        print(f"no {COMPLETION_FLAG} in {trial} within {args.timeout:g} s", flush=True)
        return 1
    snapshot(args.image, args.out)
    print(f"snapshot written to {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
