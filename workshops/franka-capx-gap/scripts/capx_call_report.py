#!/usr/bin/env python3
"""Reads the log of a cube stacking run of the kind gpt-oss-fixes and prints,
for every trial, one row per call of CaP-X's four motion functions
(goto_pose, open_gripper, close_gripper, home_pose) in the order the written
program made them.

In such a run scripts/capx_franka_api_with_fixes.py prints two lines after
each of those calls: a line "ARM <function> ..." (the point the hand was sent
to, how far each arm joint is from where CaP-X sent it, CaP-X's tolerance)
and the line "TRUTH <function> ..." of the kind measure-truth (where the
simulator has both cubes and the gripper body, the gripper's opening, the
simulator's "task completed"). This script sets them beside each other. It
measures nothing itself and decides nothing: every figure is a printed value
or a difference of two printed positions, in millimeters.

The columns of a row:
- joints off: the distance, in radians over all seven joints, between where
  CaP-X sent the arm and where the arm is. CaP-X's motion stops below its
  tolerance or after its number of steps
  (capx/envs/simulators/robosuite_base.py:174-208), so a value at or above
  the tolerance right after goto_pose or home_pose means the motion ended by
  the number of steps. "worst" is the joint that is farthest off (1 is the
  joint at the base, 7 the one that turns the hand).
- hand from sent: the gripper body (robosuite's "gripper0_right_eef") against
  the point goto_pose was given, sideways / up.
- sent from red: the point goto_pose was given against the red cube's true
  center, sideways / up. For the move to the grasp this is the error of the
  grasp point.
- hand from red: the gripper body against the red cube's true center.
- red from green: the red cube's true center against the green cube's.
- red risen: how far the red cube's center is above where it was at the
  trial's first row.
- finger: the first finger joint, 1 open, 0 shut (see capx_truth_report.py).
- done: the simulator's "task completed" at that moment.

Only the part of the log before CaP-X's first line "Generated program:" is
read (after the last trial CaP-X prints every trial's output again).

Usage:
  capx_call_report.py <container.log of a run of the kind gpt-oss-fixes>
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field

from capx_stack_check_config import ARM_MARK, TOP_GRASP_MARK, TRUTH_MARK
from capx_truth_report import (GRASP_POSITION, REPEAT_START, TRIAL_END, TRIAL_FOLDER, TRUTH_LINE, numbers,
                               sideways_mm, up_mm)

ARM_LINE = re.compile(r"^" + ARM_MARK + r" (\S+) \| sent (.*) \| z_approach (\S+) \| joints off target (.*)"
                      r" \| together (\S+) \| CaP-X stops moving below (\S+)$")
HAND_TURNED = re.compile(r"^" + TOP_GRASP_MARK + r" red cube \| .*hand turned (-?\d+) degrees")
JOINTS = 7
# The two functions that end with CaP-X's motion to a joint target
# (capx/integrations/franka/control.py:500 and :525); the gripper functions
# only step the simulator (capx/integrations/franka/common.py:110-121).
ARM_MOVERS = ("goto_pose", "home_pose")


@dataclass
class Call:
    function: str
    sent: tuple | None          # the point goto_pose was given; None for the other functions
    z_approach: float | None
    joints_off: tuple           # per joint, radians
    together: float
    tolerance: float
    truth: dict | None = None   # red, green, gripper, opening, completed; None when the log ends before the line


@dataclass
class Trial:
    number: int | None = None           # from CaP-X's line "Trial N took ..."; None when the log ends before it
    calls: list = field(default_factory=list)
    grasp_position: tuple | None = None
    hand_turned: int | None = None      # degrees, from the grasp's own line
    capx_completed: bool | None = None  # from the name CaP-X gives the trial's folder


def read_trials(lines) -> list[Trial]:
    """The trials of a log, in its order; a trial ends with CaP-X's line
    "Trial N took ... seconds". A truth line belongs to the ARM line before
    it and must name the same function."""
    trials: list[Trial] = []
    trial = Trial()
    for raw in lines:
        line = raw.rstrip("\r\n")
        if line == REPEAT_START:
            break
        if line.startswith(ARM_MARK + " "):
            match = ARM_LINE.match(line)
            if not match:
                raise ValueError(f"the log holds an ARM line in another form than this reader knows: '{line}'")
            goto = match.group(2) != "-"
            trial.calls.append(Call(function=match.group(1),
                                    sent=numbers(match.group(2), 3) if goto else None,
                                    z_approach=float(match.group(3)) if goto else None,
                                    joints_off=numbers(match.group(4), JOINTS),
                                    together=float(match.group(5)), tolerance=float(match.group(6))))
        elif line.startswith(TRUTH_MARK + " "):
            match = TRUTH_LINE.match(line)
            if not match:
                raise ValueError(f"the log holds a truth line in another form than this reader knows: '{line}'")
            if not trial.calls or trial.calls[-1].truth is not None or trial.calls[-1].function != match.group(1):
                raise ValueError(f"the truth line '{line}' does not follow an ARM line of the same function")
            trial.calls[-1].truth = {"red": numbers(match.group(2), 3), "green": numbers(match.group(3), 3),
                                     "gripper": numbers(match.group(4), 3), "opening": float(match.group(6)),
                                     "completed": match.group(7) == "1"}
        elif match := GRASP_POSITION.match(line):
            trial.grasp_position = numbers(match.group(1), 3)
        elif match := HAND_TURNED.match(line):
            trial.hand_turned = int(match.group(1))
        elif match := TRIAL_FOLDER.search(line):
            trial.capx_completed = match.group(4) == "1"
        elif match := TRIAL_END.match(line):
            trial.number = int(match.group(1))
            trials.append(trial)
            trial = Trial()
    if trial.calls:
        trials.append(trial)
    return trials


def pair(a, b) -> str:
    """Position a against position b: sideways / up, in whole millimeters."""
    if a is None or b is None:
        return "-"
    return f"{round(sideways_mm(a, b))}/{round(up_mm(a, b)):+d}"


def rows(trial: Trial) -> list[list[str]]:
    """The cells of a trial's rows, one row per call."""
    first_red = next((call.truth["red"] for call in trial.calls if call.truth), None)
    out = []
    for index, call in enumerate(trial.calls, start=1):
        truth = call.truth or {}
        worst = max(range(JOINTS), key=lambda joint: abs(call.joints_off[joint]))
        out.append([
            f"{index} {call.function}",
            f"{call.together:.3f}" + (" (stopped by steps)" if call.function in ARM_MOVERS
                                      and call.together >= call.tolerance else ""),
            f"joint {worst + 1}: {call.joints_off[worst]:+.3f}",
            pair(truth.get("gripper"), call.sent),
            pair(call.sent, truth.get("red")),
            pair(truth.get("gripper"), truth.get("red")),
            pair(truth.get("red"), truth.get("green")),
            "-" if not truth else f"{round(up_mm(truth['red'], first_red)):+d}",
            "-" if not truth else f"{truth['opening']:.2f}",
            "-" if not truth else ("yes" if truth["completed"] else "no"),
        ])
    return out


HEADS = ["call", "joints off, rad", "worst joint, rad", "hand from sent", "sent from red", "hand from red",
         "red from green", "red risen", "finger", "done"]


def report(trials: list[Trial]) -> str:
    if not trials:
        return "no trial with ARM lines found in the log\n"
    out = []
    for trial in trials:
        grasp = "-" if trial.grasp_position is None else " ".join(f"{value:.3f}" for value in trial.grasp_position)
        tolerance = trial.calls[0].tolerance if trial.calls else "-"
        out.append(f"trial {trial.number if trial.number is not None else 'unfinished'}"
                   f" | CaP-X: task completed {({None: '-', True: 'yes', False: 'no'}[trial.capx_completed])}"
                   f" | grasp point {grasp}"
                   f" | hand turned {'-' if trial.hand_turned is None else trial.hand_turned} degrees"
                   f" | CaP-X stops moving below {tolerance} rad")
        table = [HEADS] + rows(trial)
        widths = [max(len(line[column]) for line in table) for column in range(len(HEADS))]
        out.extend("  " + " | ".join(cell.ljust(width) for cell, width in zip(line, widths)).rstrip() for line in table)
        out.append("")
    completed = sum(1 for trial in trials if trial.capx_completed)
    out.append(f"CaP-X counted the task completed in {completed} of {len(trials)} trials")
    return "\n".join(out) + "\n"


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__.strip().split("Usage:")[1].strip())
        return 2
    with open(argv[1], errors="replace") as log:
        trials = read_trials(log)
    sys.stdout.write(report(trials))
    return 0 if trials else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
